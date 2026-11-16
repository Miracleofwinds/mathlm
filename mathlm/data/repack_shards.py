"""Repack an already-tokenized pool for training: pick shards, drop documents that overlap the eval
sets, and convert source (Qwen3.8) ids to the student vocab. Nothing is re-tokenized: ids go
through VocabMap.remap, which only splits the few trimmed tokens along their merge tree.

    python -m mathlm.data.repack_shards --src REL/lm/finemath --out data/pretrain/finemath \
        --vocab tokenizer/qwen38-math96k --tokens 1.5e9 --val-tokens 5e6 --decontam
    python -m mathlm.data.repack_shards --src REL/lm/fineweb_edu --out data/pretrain/fineweb_edu \
        --vocab tokenizer/qwen38-math96k --decontam
    # several pools into one, keeping out documents that repeat the data of later stages
    python -m mathlm.data.repack_shards --src REL/lm/authored REL/lm/curriculum_attributed/* --out data/pretrain_full/textbook \
        --vocab tokenizer/qwen38-math96k --decontam --drop-overlap REL/sft/train.jsonl REL/opd/opd_train_2048.jsonl

The output is the layout MixtureLoader reads (val.bin, train_00000.bin, ..., meta.json). Each
selected source shard becomes one output shard, so documents never cross shards. --tokens picks
whole source shards in a seeded random order until the budget is met; omit it to take them all.
The validation split is the sources' own val.bin files (cut to --val-tokens at a document boundary);
it is remapped but not decontaminated.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import random
import sys
import time
from multiprocessing import Pool

import numpy as np

_TOK = _DECON = _VMAP = _OVERLAP = None
OVERLAP_N = 32
_P = np.uint64(0x100000001B3)
_P_INVERSE = np.uint64(pow(int(_P), -1, 2**64))


def ngram_hashes(ids: np.ndarray, n: int = OVERLAP_N) -> np.ndarray:
    """A hash of every n-gram of a uint64 array, one per start position, wrapping mod 2^64. The same n ids give the same hash anywhere."""
    if len(ids) < n:
        return np.empty(0, dtype=np.uint64)
    powers = np.cumprod(np.full(len(ids), _P, dtype=np.uint64), dtype=np.uint64)
    inverses = np.cumprod(np.full(len(ids), _P_INVERSE, dtype=np.uint64), dtype=np.uint64)
    total = np.cumsum(ids * powers, dtype=np.uint64)
    windows = total[n - 1:].copy()
    windows[1:] -= total[:-n]
    return windows * inverses[:len(ids) - n + 1]


def _init_worker(vocab_dir: str, decontam: bool, ngram: int, overlap_path: str | None = None):
    global _TOK, _DECON, _VMAP, _OVERLAP
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from ..vocab import VocabMap

    _VMAP = VocabMap(vocab_dir)
    if overlap_path:
        _OVERLAP = np.load(overlap_path, mmap_mode="r")
    if decontam:
        from transformers import AutoTokenizer

        from .decontam import Decontaminator

        _TOK = AutoTokenizer.from_pretrained(_VMAP.info["source"], revision=_VMAP.info["source_revision"])
        _DECON = Decontaminator(n=ngram)


def _repack(args) -> dict:
    src, dst, eos = args
    arr = np.asarray(np.memmap(src, dtype=np.uint32, mode="r"))
    ends = np.flatnonzero(arr == eos) + 1
    if ends.size == 0 or ends[-1] != arr.size:
        ends = np.append(ends, arr.size)                     # trailing document without an EOS
    starts = np.concatenate([[0], ends[:-1]])
    keep = np.ones(ends.size, dtype=bool)
    overlapping = 0
    if _OVERLAP is not None and _OVERLAP.size:
        hashes = ngram_hashes(arr.astype(np.uint64))
        where = np.searchsorted(_OVERLAP, hashes)
        where[where == _OVERLAP.size] = 0
        found = np.flatnonzero(_OVERLAP[where] == hashes)
        keep[np.searchsorted(ends, found, side="right")] = False
        overlapping = int((~keep).sum())
    if _DECON is not None:
        for b in range(0, ends.size, 256):
            docs = [arr[s:e].tolist() for s, e in zip(starts[b:b + 256], ends[b:b + 256])]
            for j, text in enumerate(_TOK.batch_decode(docs, skip_special_tokens=True)):
                if _DECON.is_contaminated(text):
                    keep[b + j] = False
    if keep.any():
        kept = arr if keep.all() else np.concatenate([arr[s:e] for s, e, k in zip(starts, ends, keep) if k])
        new = _VMAP.remap(kept)
        new.tofile(dst)
    else:       # no file at all, since an empty one cannot be memory-mapped. Some authored shards overlap completely
        kept, new = arr[:0], arr[:0]
    return {"file": os.path.basename(dst), "source": os.path.basename(src), "tokens": int(new.size),
            "source_tokens": int(arr.size), "docs": int(keep.sum()), "dropped": int((~keep).sum()) - overlapping,
            "overlapping": overlapping, "split_tokens": int((_VMAP.old_to_new[kept] < 0).sum())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, nargs="+", help="pool dirs with meta.json, val.bin, train_*.bin in source ids; several become one pool")
    ap.add_argument("--out", required=True)
    ap.add_argument("--vocab", required=True, help="student tokenizer dir written by build_vocab")
    ap.add_argument("--tokens", type=float, default=0, help="train-token budget; 0 takes every shard")
    ap.add_argument("--val-tokens", type=float, default=0, help="cut val.bin to about this many tokens; 0 keeps all")
    ap.add_argument("--decontam", action="store_true", help="drop docs sharing a 13-gram with GSM8K/MATH-500 test")
    ap.add_argument("--ngram", type=int, default=13)
    ap.add_argument("--drop-overlap", nargs="*", default=[], metavar="JSONL",
                    help=f"drop docs sharing a {OVERLAP_N}-gram of ids with the input_ids of these jsonl files (source ids)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = ap.parse_args()

    from transformers import AutoTokenizer

    from ..vocab import VocabMap

    vmap = VocabMap(args.vocab)
    want = vmap.info["source_tokenizer_sha256"]
    src_metas, shards = {}, []
    for src in args.src:
        with open(os.path.join(src, "meta.json")) as f:
            src_metas[src] = json.load(f)
        if src_metas[src].get("tokenizer_sha256") not in (None, want):
            sys.exit(f"{src} was tokenized with tokenizer sha256 {src_metas[src]['tokenizer_sha256']}, "
                     f"but {args.vocab} was trimmed from {want}")
        shards += [(src, s) for s in src_metas[src]["shards"]]
    src_tok = AutoTokenizer.from_pretrained(vmap.info["source"], revision=vmap.info["source_revision"])
    eos = src_tok.convert_tokens_to_ids("<|endoftext|>")

    random.Random(args.seed).shuffle(shards)
    if args.tokens:
        picked, total = [], 0
        for src, s in shards:
            if total >= args.tokens:
                break
            picked.append((src, s))
            total += s["tokens"]
        shards = picked
    os.makedirs(args.out, exist_ok=True)
    for stale in glob.glob(os.path.join(args.out, "train_*.bin")):      # the loader reads every shard here, so a rerun must not leave any behind
        os.remove(stale)

    overlap_path = None
    if args.drop_overlap:
        hashes = []
        for path in args.drop_overlap:
            with open(path) as f:
                hashes += [ngram_hashes(np.asarray(json.loads(line)["input_ids"], dtype=np.uint64)) for line in f]
        overlap_path = os.path.join(args.out, "overlap.tmp.npy")
        np.save(overlap_path, np.unique(np.concatenate(hashes)))

    val_files = [os.path.join(src, "val.bin") for src in args.src if os.path.exists(os.path.join(src, "val.bin"))]
    if not val_files:
        sys.exit(f"none of {args.src} has a val.bin, and training evaluates every pool it reads")
    val = np.concatenate([np.asarray(np.memmap(p, dtype=np.uint32, mode="r")) for p in val_files])
    if args.val_tokens and val.size > args.val_tokens:
        ends = np.flatnonzero(val[:int(args.val_tokens)] == eos) + 1
        val = val[:ends[-1] if ends.size else int(args.val_tokens)]
    new_val = vmap.remap(val)
    new_val.tofile(os.path.join(args.out, "val.bin"))

    t0 = time.time()
    jobs = [(os.path.join(src, s["file"]), os.path.join(args.out, f"train_{i:05d}.bin"), eos)
            for i, (src, s) in enumerate(shards)]
    out = []
    try:
        with Pool(args.workers, initializer=_init_worker, initargs=(args.vocab, args.decontam, args.ngram, overlap_path)) as pool:
            for r in pool.imap(_repack, jobs):
                out.append(r)
                print(f"  {r['source']} -> {r['file']}: {r['tokens'] / 1e6:.1f}M tokens, {r['dropped']} docs dropped as contaminated, "
                      f"{r['overlapping']} as overlapping", flush=True)
    finally:
        if overlap_path:
            os.remove(overlap_path)

    with open(os.path.join(args.vocab, "tokenizer.json"), "rb") as f:
        tok_sha = hashlib.sha256(f.read()).hexdigest()
    meta = {
        "dtype": "uint32",
        "tokenizer": args.vocab,
        "tokenizer_sha256": tok_sha,
        "vocab_size": len(vmap),
        "source": [{"dir": os.path.abspath(src), "tokenizer": m.get("tokenizer"), "tokenizer_sha256": m.get("tokenizer_sha256"),
                    "tokens": m.get("tokens")} for src, m in src_metas.items()],
        "tokens": sum(r["tokens"] for r in out),
        "val_tokens": int(new_val.size),
        "docs": sum(r["docs"] for r in out),
        "dropped_contaminated": sum(r["dropped"] for r in out),
        "dropped_overlapping": sum(r["overlapping"] for r in out),
        "overlap_files": [os.path.basename(p) for p in args.drop_overlap],
        "decontam": args.decontam,
        "ngram": args.ngram,
        "split_tokens": sum(r["split_tokens"] for r in out),
        "seed": args.seed,
        "shards": [{"file": r["file"], "tokens": r["tokens"], "source": r["source"]} for r in out if r["tokens"]],
    }
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[{os.path.basename(args.out)}] {meta['tokens'] / 1e6:.1f}M train tokens in {len(out)} shards, "
          f"{meta['docs']} docs, {meta['dropped_contaminated']} dropped as contaminated, {meta['dropped_overlapping']} as overlapping, "
          f"{meta['split_tokens']} trimmed tokens split, val {meta['val_tokens'] / 1e6:.2f}M, "
          f"{time.time() - t0:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
