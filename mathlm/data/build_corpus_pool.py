"""Build a pretraining pool from the graded teacher solutions of gen_corpus.py, for a midtrain on them.

    python -m mathlm.data.build_corpus_pool --shards data/corpus/qwen35_4b/out --out data/pretrain_full/corpus_4b --expect-shards 82
    python -m mathlm.data.build_corpus_pool --shards data/corpus/qwen35_4b/out data/corpus/qwen35_4b_cont/out \
        data/corpus/qwen35_4b_new/out data/corpus/qwen35_4b_tail/out data/corpus/qwen35_9b_tail/out \
        data/corpus/qwen35_9b_expr/out --rewritten data/corpus/qwen35_4b_tail/out data/corpus/qwen35_9b_tail/out \
        --out data/pretrain_full/corpus_4b_v2 --expect-shards 82 --val-from-first                    # with no token limit

--rewritten names the directories of runs that wrote problems again from the start (JOB=tail and tail9b of 2026-11-12,
by the user's choice: no solution goes on from a cut one). A problem with a row there, solved or not, keeps only the
solutions found there; its solutions in the other directories, such as the continuations of JOB=cont, are dropped
("replaced by a rewrite"). A problem the run did not reach keeps what it has.

A solution with "</think>" in it (the teacher drifted into thinking, although its prompt turns thinking off, and closed
it) gives a document of the part after it only: about 1,000 tokens of plain solution after some 8,000 of thinking, whose
boxed answer is the graded one. The student has no thinking mode (mathlm/chat.py), and thinking text with its "Wait"s
taught the student to loop in the RKL run of 2026-11-11. With no boxed answer after it, the row gives nothing. corpus_4b
(2026-11-10) has no such row, its samples having stopped at 1,024 tokens; of the runs with no limit, 14,655 documents are
such parts (cont 2,132, new and new2 8,631, tail 3,892).

WebInstruct's answers of the type "Expression" that problem_sets.parse_number read as one number were graded as that
number (rel_tol > 0). When such an answer is more than a plain number ('t/5', 'p > 0', '\\pi/4'), the grade compared only
the one number found in it, and '5t' passed for 't/5'. Those rows are kept only if math-verify finds the answer right as
well (is_correct with rel_tol 0): of the 5,514 such rows of new and new2 graded correct, it agreed on 42%. A plain number
('1,250', '\\frac{18}{3}', '3 \\times 10^{8}') keeps its numeric grade, which math-verify misreads ('1,250' as a pair).

Each kept solution becomes one document: the problem and the solution in the chat format of SFT and evaluation
(chat.format_example with the boxed instruction), then <|endoftext|>, in the student's token ids. The pool has the layout
of the other pools (train_*.bin, val.bin, meta.json), so pretrain.py reads it through `mixture`.

Kept are the solutions that are correct and ended on their own (finish "stop": not cut at a token limit, not stopped by
gen_corpus's loop guard), a problem's identical solutions once, at most --per-problem of them across all directories.
Several --shards directories are read in order: the 4B corpus of 2026-11-10, whose samples were cut at 1,024 tokens, then
those samples written on with no limit (JOB=cont of scripts/colab_gen_start.py; a cut sample of the first directory is
dropped as cut, and its continuation, a row of its own, is kept if it ended and is correct), then new problems (JOB=new). A row is dropped when its text carries a chat marker: OpenMathInstruct-2 has problems with Llama's
"<|eom_id|>" left in, and a Qwen marker in the text would become a special token and break the turn structure.

The documents are written in random order. In the shards a problem's solutions follow each other, and pretrain.py reads
windows of several documents with nothing masked between them, so in shard order the model could copy an answer from the
solution before it.

val.bin holds one solution each of --val-problems problems, and none of their solutions is in train. They are drawn from
--val-sources only (default omi2 and numina): GSM8K and MATH train problems have rephrasings in MetaMathQA, which would
stay in train. Accuracy on unseen problems is measured on data/pool/dev.jsonl (run_eval --problems), not here.
val_problems.txt lists their ids.

--val-from-first draws the val problems from the first --shards directory only, as a pool of that directory alone draws
them (the same --seed, --val-problems and --val-sources), and the val document of each is that pool's too, so val.bin is
the same file: corpus_4b_v2 keeps the val of corpus_4b, whose 2,000 problems stay out of its train, and the val loss of a
midtrain on it compares with midtrain2's. The other directories' solutions of those problems are left out. A rewrite that
takes the first directory's solutions of a val problem away would change val.bin, and stops the build.
"""
from __future__ import annotations

import argparse
import glob
import gzip
import hashlib
import json
import os
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ..chat import EOS, MATH_INSTRUCTION, format_example
from .problem_sets import is_correct

MARKER = re.compile(r"<\|[A-Za-z_]+\|>")        # a chat marker of some model, as "<|eom_id|>"; "$|x|>3$" does not match
THINK_END = "</think>"
PLAIN_NUMBER = re.compile(r"[-+]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)(?:\s*/\s*\d+(?:\.\d+)?)?"                    # 1,250.5 or 3/4
                          r"|[-+]?\\[dt]?frac\s*\{\s*[-+]?\d+(?:\.\d+)?\s*\}\s*\{\s*\d+(?:\.\d+)?\s*\}"     # \frac{18}{3}
                          r"|[-+]?\d+(?:\.\d+)?\s*(?:\\times|\\cdot|\*|×)\s*10\s*\^\s*\{?\s*[-+]?\d+\s*\}?")  # 3\times10^{8}
GENERATION_KEYS = ("teacher", "config", "n", "temperature", "top_p", "max_new_tokens", "max_model_len", "loop_guard")
_TOK = None
_ADDED = None
_EOS = None


def _init(tokenizer: str) -> None:
    global _TOK, _ADDED, _EOS
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from transformers import AutoTokenizer

    _TOK = AutoTokenizer.from_pretrained(tokenizer)
    _ADDED = np.array(sorted(_TOK.get_added_vocab().values()), dtype=np.int64)     # ChatML markers, <think>, <tool_call>, ...
    _EOS = _TOK.convert_tokens_to_ids(EOS)


def graded_as_number(r: dict) -> bool:
    """A WebInstruct expression answer that was graded as the one number parse_number found in it, and is more than a
    plain number, so that math-verify must agree as well (see the module docstring)."""
    if r.get("answer_type") != "Expression" or not r.get("rel_tol", 0) > 0:
        return False
    answer = re.sub(r"\{/?eq\}", "", r["answer"]).strip().strip("$").strip()
    return PLAIN_NUMBER.fullmatch(answer) is None


def document_text(r: dict) -> str | None:
    """The solution text of a correct finished row's document: the part after "</think>" if it has one (None when that
    part has no boxed answer), else the whole solution."""
    sol = r["solution"]
    if THINK_END not in sol:
        return sol
    sol = sol.split(THINK_END, 1)[1].strip()
    return sol if "\\boxed" in sol else None


def encode_shard(job: tuple[str, int]) -> tuple[np.ndarray, np.ndarray, list[str], list[str], Counter, list[str]]:
    """One graded shard -> (the token ids of its kept documents, their lengths, problem ids and sources, counts, the ids of
    all its problems)."""
    path, per_problem = job
    stats: Counter = Counter()
    texts, pids, sources, after_think = [], [], [], []
    kept: dict[str, set[str]] = {}
    with gzip.open(path, "rt") as f:
        for line in f:
            r = json.loads(line)
            stats["samples"] += 1
            mine = kept.setdefault(r["id"], set())
            if r["finish"] == "length":
                stats["cut at the token limit"] += 1
                continue
            if r["finish"] != "stop":                          # "loop": stopped by gen_corpus's loop guard
                stats[f"ended by {r['finish']}"] += 1
                continue
            if not r["correct"]:
                stats["wrong answer"] += 1
                continue
            if graded_as_number(r) and not is_correct(r["pred"], r["answer"], 0.0):
                stats["an expression graded as one number, not confirmed by math-verify"] += 1
                continue
            sol = document_text(r)
            if sol is None:
                stats["no boxed answer after </think>"] += 1
            elif MARKER.search(r["problem"]) or MARKER.search(sol):
                stats["chat marker in the text"] += 1
            elif sol in mine:
                stats["same as another solution"] += 1
            elif len(mine) >= per_problem:
                stats["over the per-problem limit"] += 1
            else:
                mine.add(sol)
                texts.append("".join(format_example(r["problem"], sol, MATH_INSTRUCTION)))
                pids.append(r["id"])
                sources.append(r["source"])
                after_think.append(THINK_END in r["solution"])
    seen = list(kept)
    docs, out_pids, out_sources = [], [], []
    for i in range(0, len(texts), 2048):
        for j, ids in enumerate(_TOK(texts[i:i + 2048], add_special_tokens=False)["input_ids"], start=i):
            ids = np.asarray(ids, dtype=np.int64)
            if np.isin(ids, _ADDED).sum() != 4:         # <|im_start|> and <|im_end|> twice each, and nothing else
                stats["special token in the text"] += 1
                continue
            docs.append(np.append(ids, _EOS).astype(np.uint32))
            out_pids.append(pids[j])
            out_sources.append(sources[j])
            stats["documents of the part after </think>"] += after_think[j]
    lengths = np.array([d.size for d in docs], dtype=np.int64)
    tokens = np.concatenate(docs) if docs else np.empty(0, dtype=np.uint32)
    return tokens, lengths, out_pids, out_sources, stats, seen


def graded_shards(directory: str) -> list[str]:
    return sorted(p for p in glob.glob(os.path.join(directory, "shard_*.jsonl.gz")) if ".raw." not in os.path.basename(p))


def build(shards: str | list[str], out: str, tokenizer: str = "tokenizer/qwen38-math96k", per_problem: int = 3,
          val_problems: int = 2000, val_sources: tuple[str, ...] = ("omi2", "numina"), shard_tokens: float = 50e6,
          seed: int = 0, workers: int = 0, expect_shards: int = 0, rewritten: tuple[str, ...] = (),
          val_from_first: bool = False) -> dict:
    """Write the pool to `out` and return its meta.json. workers=0 tokenizes in this process. `shards` is one directory of
    graded shards or a list of them, read in that order; expect_shards checks the first. A problem with a row in one of
    the `rewritten` directories (runs that wrote problems again from the start) keeps only the solutions found there.
    val_from_first gives the val.bin of a pool of the first directory alone (see the module docstring)."""
    dirs = [shards] if isinstance(shards, str) else list(shards)
    by_dir = {d: graded_shards(d) for d in dirs}
    paths = [p for d in dirs for p in by_dir[d]]
    for d in dirs:
        if not by_dir[d]:
            raise SystemExit(f"no graded shards (shard_*.jsonl.gz) in {d}")
    redo_dirs = {os.path.normpath(d) for d in rewritten}
    if redo_dirs - {os.path.normpath(d) for d in dirs}:
        raise SystemExit(f"--rewritten {sorted(redo_dirs)}: each must also be one of the --shards directories")
    if os.path.exists(out):
        raise SystemExit(f"{out} exists already; remove it or name another directory")
    numbers = [int(os.path.basename(p).split("_")[1].split(".")[0]) for p in by_dir[dirs[0]]]
    if expect_shards and numbers != list(range(expect_shards)):
        missing = sorted(set(range(expect_shards)) - set(numbers))
        raise SystemExit(f"expected shards 0 to {expect_shards - 1} in {dirs[0]}, found {len(numbers)}; missing {missing}")
    jobs = [(p, per_problem) for p in paths]
    if workers > 0:
        with ProcessPoolExecutor(workers, initializer=_init, initargs=(tokenizer,)) as ex:
            results = list(ex.map(encode_shard, jobs))
    else:
        _init(tokenizer)
        results = [encode_shard(j) for j in jobs]

    parts = [r[0] for r in results]                                     # one token array per input shard
    lengths = np.concatenate([r[1] for r in results])
    part_of = np.concatenate([np.full(len(r[1]), i) for i, r in enumerate(results)])
    starts = np.concatenate([np.cumsum(r[1]) - r[1] for r in results])
    pids = [p for r in results for p in r[2]]
    sources = [s for r in results for s in r[3]]
    stats: Counter = sum((r[4] for r in results), Counter())
    stats["problems"] = len({p for r in results for p in r[5]})
    if redo_dirs:                                 # a problem written again from the start keeps only those solutions
        in_redo = [os.path.normpath(os.path.dirname(p)) in redo_dirs for p in paths]       # per input shard
        redone = {p for r, here in zip(results, in_redo) if here for p in r[5]}
        keep = [i for i, p in enumerate(pids) if in_redo[part_of[i]] or p not in redone]
        stats["replaced by a rewrite"] = len(pids) - len(keep)
        keep = np.array(keep, dtype=np.int64)
        lengths, part_of, starts = lengths[keep], part_of[keep], starts[keep]
        pids = [pids[i] for i in keep]
        sources = [sources[i] for i in keep]
    keep, per = [], Counter()                     # the per-problem limit across shards and directories, first ones first
    for i, p in enumerate(pids):
        per[p] += 1
        if per[p] <= per_problem:
            keep.append(i)
    if len(keep) < len(pids):
        stats["over the per-problem limit"] += len(pids) - len(keep)
        keep = np.array(keep, dtype=np.int64)
        lengths, part_of, starts = lengths[keep], part_of[keep], starts[keep]
        pids = [pids[i] for i in keep]
        sources = [sources[i] for i in keep]
    stats["documents"] = len(pids)
    stats["problems with a document"] = len(set(pids))
    if not pids:
        raise SystemExit(f"no solution was kept from {len(paths)} shards")

    rng = np.random.default_rng(seed)
    n_first = len(by_dir[dirs[0]])                # results[:n_first] are the first directory's shards
    if val_from_first:                            # as a pool of the first directory alone: its documents, before any rewrite
        drawn_from = ((p, s) for r in results[:n_first] for p, s in zip(r[2], r[3]))
    else:
        drawn_from = zip(pids, sources)
    eligible = sorted({p for p, s in drawn_from if s.split("/")[0] in val_sources})
    if len(eligible) < val_problems:
        raise SystemExit(f"only {len(eligible)} problems from {val_sources} have a kept solution, fewer than --val-problems {val_problems}")
    held_out = set(rng.choice(len(eligible), size=val_problems, replace=False).tolist())
    held_out = {eligible[i] for i in held_out}
    val_rows, train_rows, in_val = [], [], set()
    for i, p in enumerate(pids):
        if p not in held_out:
            train_rows.append(i)
        elif p not in in_val:                       # one solution of a held-out problem is the val document
            in_val.add(p)
            val_rows.append(i)
    stats["left out with a val problem"] = len(pids) - len(train_rows) - len(val_rows)
    if val_from_first and (len(val_rows) < val_problems or any(part_of[i] >= n_first for i in val_rows)):
        raise SystemExit("--val-from-first: a val problem has no solution of the first directory left (a rewrite replaced "
                         "it), so val.bin would not be that of a pool of the first directory alone")
    train_rows = np.array(train_rows, dtype=np.int64)[rng.permutation(len(train_rows))]

    def write(name: str, rows) -> int:
        tokens = np.concatenate([parts[part_of[i]][starts[i]:starts[i] + lengths[i]] for i in rows])
        tokens.tofile(os.path.join(out, name))
        return int(tokens.size)

    os.makedirs(out)
    val_tokens = write("val.bin", val_rows)
    with open(os.path.join(out, "val_problems.txt"), "w") as f:
        f.write("".join(f"{p}\n" for p in sorted(held_out)))
    ends = np.cumsum(lengths[train_rows])
    n_files = max(1, round(int(ends[-1]) / shard_tokens))           # equal files, so no small last one
    cuts = sorted({0, len(train_rows)} | {int(np.searchsorted(ends, ends[-1] * k / n_files)) + 1 for k in range(1, n_files)})
    files = []
    for k, (a, b) in enumerate(zip(cuts, cuts[1:])):
        name = f"train_{k:05d}.bin"
        files.append({"file": name, "tokens": write(name, train_rows[a:b])})

    by_source: Counter = Counter()
    for i in train_rows:
        by_source[sources[i].split("/")[0]] += int(lengths[i])
    source = []
    for d in dirs:
        generation = {}
        done = by_dir[d][0][:-len("jsonl.gz")] + "done"
        if os.path.exists(done):
            with open(done) as f:
                generation = {k: v for k, v in json.load(f).items() if k in GENERATION_KEYS}
        source.append({"dir": os.path.normpath(d), "shards": len(by_dir[d]), **generation})
    with open(os.path.join(tokenizer, "tokenizer.json"), "rb") as f:
        tok_sha = hashlib.sha256(f.read()).hexdigest()
    meta = {
        "dtype": "uint32", "tokenizer": tokenizer, "tokenizer_sha256": tok_sha,
        "tokens": int(ends[-1]), "val_tokens": val_tokens, "docs": len(train_rows), "val_docs": len(val_rows),
        "format": "chat.format_example(problem, solution, MATH_INSTRUCTION), then <|endoftext|>; documents in random order",
        "source": source[0], "sources": source,
        "per_problem": per_problem, "val_problems": val_problems, "val_sources": list(val_sources), "seed": seed,
        "val_from_first": val_from_first, "val_problem_ids": "val_problems.txt", "rewritten": sorted(redo_dirs),
        "counts": dict(stats), "train_tokens_by_source": dict(by_source.most_common()),
        "mean_doc_tokens": round(float(lengths.mean()), 1), "max_doc_tokens": int(lengths.max()),
        "doc_tokens_p50_p90_p99": [int(np.percentile(lengths, q)) for q in (50, 90, 99)],
        "docs_over_4096": int((lengths > 4096).sum()), "tokens_in_docs_over_4096": int(lengths[lengths > 4096].sum()),
        "shards": files,
    }
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shards", required=True, nargs="+",
                    help="directories of graded shards (shard_XXXXX.jsonl.gz) from gen_corpus.py, read in this order")
    ap.add_argument("--out", required=True, help="the new pool directory, which must not exist yet")
    ap.add_argument("--tokenizer", default="tokenizer/qwen38-math96k")
    ap.add_argument("--per-problem", type=int, default=3, help="keep at most this many solutions of a problem")
    ap.add_argument("--val-problems", type=int, default=2000)
    ap.add_argument("--val-sources", nargs="+", default=["omi2", "numina"])
    ap.add_argument("--shard-tokens", type=float, default=50e6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--expect-shards", type=int, default=0, help="stop unless exactly the shards 0 to N-1 are there (0: no check)")
    ap.add_argument("--rewritten", nargs="+", default=[],
                    help="--shards directories of runs that wrote problems again from the start: a problem with a row there "
                         "keeps only the solutions found there")
    ap.add_argument("--val-from-first", action="store_true",
                    help="draw the val problems from the first --shards directory only, so that val.bin is that of a pool of "
                         "the first directory alone (corpus_4b_v2 keeps corpus_4b's)")
    args = ap.parse_args()

    meta = build(args.shards, args.out, args.tokenizer, args.per_problem, args.val_problems, tuple(args.val_sources),
                 args.shard_tokens, args.seed, args.workers, args.expect_shards, tuple(args.rewritten),
                 val_from_first=args.val_from_first)
    c = meta["counts"]
    print(f"{sum(s['shards'] for s in meta['sources'])} shards: {c['samples']:,} samples of {c['problems']:,} problems; "
          f"{c['problems with a document']:,} problems have a kept solution")
    print("  dropped: " + ", ".join(f"{k} {v:,}" for k, v in c.items()
                                    if k not in ("samples", "problems", "documents", "problems with a document",
                                                 "documents of the part after </think>")))
    print(f"  documents of the part after </think> (before the per-problem limit and val): "
          f"{c.get('documents of the part after </think>', 0):,}")
    total = meta["tokens"]
    print("  train tokens by source: " + ", ".join(f"{k} {v / total:.1%}" for k, v in meta["train_tokens_by_source"].items()))
    print(f"{args.out}: {meta['docs']:,} documents and {total:,} tokens in {len(meta['shards'])} files "
          f"(mean {meta['mean_doc_tokens']}, longest {meta['max_doc_tokens']}); val {meta['val_docs']:,} documents, "
          f"{meta['val_tokens']:,} tokens; {meta['docs_over_4096']:,} documents longer than 4,096 tokens "
          f"({meta['tokens_in_docs_over_4096'] / total:.1%} of the tokens)")


if __name__ == "__main__":
    main()
