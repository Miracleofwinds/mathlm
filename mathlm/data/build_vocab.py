"""Trim the Qwen3.8 tokenizer to the student vocabulary.

The source vocab has 248,077 tokens, most of them for languages this project never sees: in the
10.8B-token admitted release, the top 82K ids cover 99.9% of tokens and the math task text uses
29K distinct ids. The student keeps a subset, which halves the 100M model's compute (the lm_head
was 76% of it), while the teachers keep the full vocab: OPD reads the teacher's logits at the kept
rows (mathlm/vocab.py has the id maps).

Kept, in this order:
  1. the --top-k most frequent ids in the pretraining shards (--count-dirs, source ids)
  2. every id used by the task data (--task-jsonl input_ids, GSM8K / MATH-500 in the chat format)
     and every added token (<|im_start|>, <|im_end|>, <think>, ...)
  3. ids a teacher gives p >= --teacher-tau somewhere on math solutions (optional, --teacher)
  4. every token that no merge produces (the 256 byte symbols among them): any text stays encodable
  5. the merge parents of everything kept, recursively, so BPE can still build each kept token
Student ids follow source order, so the added tokens stay at the end. For text whose source
tokens are all kept, the trimmed tokenizer gives exactly the remapped source ids.

    python -m mathlm.data.build_vocab --out tokenizer/qwen38-math96k --top-k 98304 \
        --count-dirs REL/lm/fineweb_edu REL/lm/finemath REL/lm/authored REL/lm/curriculum_attributed \
        --task-jsonl REL/sft/train.jsonl REL/sft/val.jsonl REL/opd/opd_train_2048.jsonl \
        --teacher Qwen/Qwen3.5-0.8B --teacher-jsonl REL/sft/train.jsonl

Writes tokenizer.json, tokenizer_config.json and chat_template.jinja (a normal HF tokenizer) plus
vocab.json (kept source ids and how each group was chosen).
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import shutil
import time
from multiprocessing import Pool

import numpy as np


def _count(args) -> np.ndarray:
    path, size = args
    a = np.memmap(path, dtype=np.uint32, mode="r")
    c = np.zeros(size, dtype=np.int64)
    for i in range(0, a.size, 1 << 26):
        c += np.bincount(a[i:i + (1 << 26)], minlength=size)[:size]
    return c


def corpus_counts(dirs: list[str], size: int, workers: int) -> np.ndarray:
    files = sorted(f for d in dirs for f in glob.glob(os.path.join(d, "**", "train_*.bin"), recursive=True))
    if not files:
        raise FileNotFoundError(f"no train_*.bin under {dirs}")
    total = np.zeros(size, dtype=np.int64)
    with Pool(workers) as pool:
        for c in pool.imap_unordered(_count, [(f, size) for f in files]):
            total += c
    print(f"counted {total.sum():,} tokens in {len(files)} shards")
    return total


def task_ids(tok, jsonl_paths: list[str], eval_sets: list[str], size: int) -> np.ndarray:
    from ..chat import format_example
    from .problem_sets import load_problems

    used = np.zeros(size, dtype=bool)
    for path in jsonl_paths:
        with open(path) as f:
            for line in f:
                if line.strip():
                    used[json.loads(line)["input_ids"]] = True
    for name in eval_sets:
        for split in ("train", "test") if name == "gsm8k" else ("test",):
            texts = ["".join(format_example(r["problem"], r["solution"])) for r in load_problems(name, split)]
            for ids in tok(texts, add_special_tokens=False)["input_ids"]:
                used[ids] = True
    return used


def teacher_ids(teacher: str, jsonl: str | None, n_texts: int, tau: float, size: int) -> np.ndarray:
    """Teacher-forced pass over math solutions: ids the teacher gives p >= tau at some position."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .problem_sets import load_problems

    pairs = [(r["problem"], r["solution"]) for r in load_problems("math500", "test")[:n_texts // 4]]
    pairs += [(r["problem"], r["solution"]) for r in load_problems("gsm8k", "test")[:n_texts // 4]]
    if jsonl:
        rows = []
        with open(jsonl) as f:
            for line in f:
                m = json.loads(line)["messages"]
                if [x["role"] for x in m] == ["user", "assistant"]:
                    rows.append((m[0]["content"], m[1]["content"]))
        step = max(1, len(rows) // (n_texts - len(pairs)))
        pairs += rows[::step][:n_texts - len(pairs)]
    tok = AutoTokenizer.from_pretrained(teacher)
    model = AutoModelForCausalLM.from_pretrained(teacher, dtype=torch.float32).eval()
    maxp = torch.zeros(size)
    t0 = time.time()
    with torch.no_grad():
        for prob, sol in pairs:
            prompt = tok.apply_chat_template([{"role": "user", "content": prob}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)
            p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
            ids = p_ids + tok(sol + "<|im_end|>", add_special_tokens=False)["input_ids"]
            logits = model(input_ids=torch.tensor([ids])).logits[0, len(p_ids) - 1:-1, :size].float()
            maxp = torch.maximum(maxp, torch.softmax(logits, -1).max(0).values)
    print(f"teacher pass: {len(pairs)} solutions in {time.time() - t0:.0f}s")
    return (maxp >= tau).numpy()


def close_over_merges(keep: np.ndarray, vocab: dict[str, int], merges: list) -> int:
    """Keep every token no merge produces, and the merge parents of every kept token (in place);
    returns how many tokens this added."""
    parents: dict[int, tuple[int, int]] = {}
    for m in merges:
        a, b = m.split(" ", 1) if isinstance(m, str) else m
        parents.setdefault(vocab[a + b], (vocab[a], vocab[b]))
    before = int(keep.sum())
    keep[[i for i in vocab.values() if i not in parents]] = True        # bytes and other non-merge tokens
    stack = list(np.flatnonzero(keep))
    while stack:
        for q in parents.get(int(stack.pop()), ()):
            if not keep[q]:
                keep[q] = True
                stack.append(q)
    return int(keep.sum()) - before


def write_tokenizer(src_dir: str, out: str, kept: np.ndarray) -> None:
    new_id = {int(old): i for i, old in enumerate(kept)}
    with open(os.path.join(src_dir, "tokenizer.json")) as f:
        tj = json.load(f)
    model = tj["model"]
    model["vocab"] = {t: new_id[i] for t, i in model["vocab"].items() if i in new_id}
    kept_str = model["vocab"]
    merges = []
    for m in model["merges"]:
        a, b = m.split(" ", 1) if isinstance(m, str) else m
        if a in kept_str and b in kept_str and a + b in kept_str:
            merges.append(m)
    model["merges"] = merges
    tj["added_tokens"] = [dict(t, id=new_id[t["id"]]) for t in tj["added_tokens"] if t["id"] in new_id]
    with open(os.path.join(out, "tokenizer.json"), "w") as f:
        json.dump(tj, f, ensure_ascii=False)

    with open(os.path.join(src_dir, "tokenizer_config.json")) as f:
        tc = json.load(f)
    tc["added_tokens_decoder"] = {str(new_id[int(k)]): v for k, v in tc["added_tokens_decoder"].items()
                                  if int(k) in new_id}
    # Without the source's config.json, AutoTokenizer would build "Qwen2Tokenizer", whose __init__
    # replaces the pre-tokenizer with Qwen2's regex (no \p{M}: combining marks split differently).
    # The generic class loads tokenizer.json as written.
    tc["tokenizer_class"] = "PreTrainedTokenizerFast"
    with open(os.path.join(out, "tokenizer_config.json"), "w") as f:
        json.dump(tc, f, ensure_ascii=False, indent=2)
    if os.path.exists(os.path.join(src_dir, "chat_template.jinja")):
        shutil.copy(os.path.join(src_dir, "chat_template.jinja"), out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--source", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--top-k", type=int, default=98_304)
    ap.add_argument("--count-dirs", nargs="+", required=True, help="pool dirs with train_*.bin in source ids")
    ap.add_argument("--task-jsonl", nargs="*", default=[], help="jsonl rows with input_ids in source ids")
    ap.add_argument("--eval-sets", nargs="*", default=["gsm8k", "math500"])
    ap.add_argument("--teacher", default="", help="e.g. Qwen/Qwen3.5-0.8B; empty skips the teacher pass")
    ap.add_argument("--teacher-jsonl", default=None, help="SFT rows (messages) mixed into the teacher pass")
    ap.add_argument("--teacher-texts", type=int, default=64)
    ap.add_argument("--teacher-tau", type=float, default=1e-4)
    ap.add_argument("--pad-to", type=int, default=128, help="model vocab_size is rounded up to a multiple of this")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    src_json = hf_hub_download(args.source, "tokenizer.json")
    src_dir = os.path.dirname(src_json)
    for name in ("tokenizer_config.json", "chat_template.jinja"):
        try:
            hf_hub_download(args.source, name)
        except Exception:
            pass
    revision = os.path.basename(src_dir)                 # .../snapshots/<commit>/tokenizer.json
    tok = AutoTokenizer.from_pretrained(args.source)
    size = len(tok)

    counts = corpus_counts(args.count_dirs, size, args.workers)
    order = np.argsort(-counts, kind="stable")
    keep = np.zeros(size, dtype=bool)
    keep[order[:args.top_k]] = True
    groups = {"top_k": int(keep.sum())}

    needed = task_ids(tok, args.task_jsonl, args.eval_sets, size)
    needed[size - len(tok.added_tokens_decoder):] = True  # added tokens sit at the end of the source vocab
    groups["task_and_added"] = int((needed & ~keep).sum())
    keep |= needed
    if args.teacher:
        t_ids = teacher_ids(args.teacher, args.teacher_jsonl, args.teacher_texts, args.teacher_tau, size)
        groups["teacher"] = int((t_ids & ~keep).sum())
        keep |= t_ids
    with open(src_json) as f:
        model = json.load(f)["model"]
    groups["merge_closure_and_base"] = close_over_merges(keep, model["vocab"], model["merges"])

    kept = np.flatnonzero(keep)
    os.makedirs(args.out, exist_ok=True)
    write_tokenizer(src_dir, args.out, kept)
    n = int(counts.sum())
    info = {
        "source": args.source,
        "source_revision": revision,
        "source_tokenizer_sha256": hashlib.sha256(open(src_json, "rb").read()).hexdigest(),
        "source_size": size,
        "size": len(kept),
        "model_vocab_size": int(math.ceil(len(kept) / args.pad_to) * args.pad_to),
        "top_k": args.top_k,
        "groups": groups,
        "teacher": args.teacher or None,
        "teacher_tau": args.teacher_tau if args.teacher else None,
        "corpus_tokens": n,
        "corpus_tokens_trimmed": int(counts[~keep].sum()),
        "kept_old_ids": kept.tolist(),
    }
    with open(os.path.join(args.out, "vocab.json"), "w") as f:
        json.dump(info, f)

    trimmed = AutoTokenizer.from_pretrained(args.out)
    assert len(trimmed) == len(kept), f"trimmed tokenizer has {len(trimmed)} tokens, expected {len(kept)}"
    from tokenizers import Tokenizer

    raw = Tokenizer.from_file(src_json)       # the source tokenizer.json, not a class that rebuilds parts of it
    for part in ("normalizer", "pre_tokenizer", "decoder"):
        assert str(getattr(trimmed.backend_tokenizer, part)) == str(getattr(raw, part)), part
    for t in ("<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"):
        assert trimmed.convert_tokens_to_ids(t) == int(np.searchsorted(kept, tok.convert_tokens_to_ids(t))), t
    print(json.dumps({k: v for k, v in info.items() if k != "kept_old_ids"}, indent=1))
    print(f"trimmed tokens are {info['corpus_tokens_trimmed'] / n:.4%} of the corpus -> {args.out}")


if __name__ == "__main__":
    main()
