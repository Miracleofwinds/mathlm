"""List the teacher's solutions that were cut at the token limit, for gen_corpus.py to go on with from where they stopped.

    python -m mathlm.data.build_continuations --shards data/corpus/qwen35_4b/out --out data/pool_new/cont.jsonl
    gzip -c data/pool_new/cont.jsonl > ~/cont.jsonl.gz                 # what scripts/colab_gen_watch.sh uploads (JOB=cont)
    -> rows {id, sample, problem, answer, source, prefix, prefix_tokens, tier}

The 4B corpus (2026-11-09/10, 3 samples per problem at temperature 0.7) was written with a limit of 1,024 new tokens, and
49% of its samples hit it: 1.2B of its 1.9B tokens. They were long, not looping (0.5% repeated themselves at the end). A
cut sample is the beginning of a sample drawn with no limit, so sampling its rest from where it stopped gives what a run
with no limit would have given, for the price of the rest alone. Its row carries the text so far as `prefix` and its
token count as `prefix_tokens`; gen_corpus puts the prefix after the prompt and appends what follows.

Rows come in tiers, most useful first, each in the order of the shards (whose problems are in random order), so a run that
stops early has done the first part of the first tier:
    1  one cut sample (the lowest-numbered) of each problem with no correct finished sample: 377,280 problems, 47% of all,
       of which 347,305 had all three samples cut. These problems have no solution in the corpus at all.
    2  the other cut samples of those problems (712,271): more solutions of the problems that need long ones.
    3  the cut samples of problems that do have a correct finished one (105,970).
--tiers picks them (default 1).

The first run (JOB=cont, 2026-11-12, 25,000 rows of tier 1) showed that the source decides the price. Two thirds of tier 1 is
omi2/augmented_math, Llama-written problems with majority-vote answers: 24.8% were solved, at 31k generated tokens per
solved problem. cn_k12, orca_math, the MATH and GSM rephrasings and amc_aime came to 8.3k per solved problem (40.1%).
--sources keeps the rows whose source starts with one of the given prefixes, written in the order of the prefixes (each in
shard order), so a run cut short by its hours has done the best ones. --skip leaves out the problems already written on,
listed by the graded shards of earlier runs (gen_corpus output directories).

--from-start writes the problems alone ({id, problem, answer, source}, without the cut text), for gen_corpus to sample from
the start. The second round does that, by the user's choice: no solution goes on from a cut one, so the whole solution
comes from one sample. That includes the 5,567 problems of these sources that cont wrote on; build_corpus_pool
--rewritten then drops their continuations for what the rewrite gives. On these problems a fresh sample costs more than
going on: 92.9% of their samples of 2026-11-10 were cut and the ones that ended were all wrong, so it comes to about 4,100
tokens (the cut part again) against 3,344 for the rest alone, and solves about 37% against 40%, if the ones that end early
stay wrong. The second round (81,934 problems):

    python -m mathlm.data.build_continuations --shards data/corpus/qwen35_4b/out --out data/pool_new/tail.jsonl \\
        --from-start --sources math/train omi2/math metamath/MATH_ numina/amc_aime numina/cn_k12 metamath/GSM_ \\
        gsm8k/train numina/orca_math omi2/augmented_gsm8k
    gzip -c data/pool_new/tail.jsonl > ~/tail.jsonl.gz                 # JOB=tail
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import shutil
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

FIELDS = ("id", "problem", "answer", "source")


def tiers_of_shard(path: str) -> tuple[dict[int, list[dict]], Counter]:
    """The cut samples of one graded shard, by tier."""
    by_id: dict[str, list[dict]] = {}
    with gzip.open(path, "rt") as f:
        for line in f:
            r = json.loads(line)
            by_id.setdefault(r["id"], []).append(r)
    out: dict[int, list[dict]] = {1: [], 2: [], 3: []}
    stats: Counter = Counter()
    for samples in by_id.values():
        cut = sorted((r for r in samples if r["finish"] == "length"), key=lambda r: r["sample"])
        solved = any(r["correct"] and r["finish"] != "length" for r in samples)
        stats["problems"] += 1
        stats["solved" if solved else ("unsolved, some cut" if cut else "unsolved, none cut")] += 1
        for i, r in enumerate(cut):
            tier = 3 if solved else (1 if i == 0 else 2)
            out[tier].append({**{k: r[k] for k in FIELDS}, "sample": r["sample"], "prefix": r["solution"],
                              "prefix_tokens": r["new_tokens"], "tier": tier})
    return out, stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shards", required=True, help="the directory of graded shards from gen_corpus.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tiers", default="1", help="comma-separated tiers to list, in this order")
    ap.add_argument("--sources", nargs="+", default=None,
                    help="keep the rows whose source starts with one of these prefixes, in this order (default: all)")
    ap.add_argument("--skip", nargs="+", default=[],
                    help="directories of graded shards of earlier continuation runs; their problems are left out")
    ap.add_argument("--from-start", action="store_true",
                    help="write the problems alone, without the cut text, to be sampled from the start")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = ap.parse_args()

    tiers = [int(t) for t in args.tiers.split(",")]
    if not tiers or any(t not in (1, 2, 3) for t in tiers) or len(set(tiers)) != len(tiers):
        raise SystemExit(f"--tiers {args.tiers!r}: name tiers among 1, 2, 3, each once")
    paths = sorted(p for p in glob.glob(os.path.join(args.shards, "shard_*.jsonl.gz")) if ".raw." not in p)
    if not paths:
        raise SystemExit(f"no graded shards in {args.shards}")
    skip = done_ids(args.skip)
    groups = args.sources or [""]                              # "" is a prefix of every source
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    parts = {(t, g): args.out + f".tier{t}.{g}.tmp" for t in tiers for g in range(len(groups))}
    files = {k: open(p, "w") for k, p in parts.items()}
    stats: Counter = Counter()
    counts: Counter = Counter()
    with ProcessPoolExecutor(args.workers) as ex:
        for out, s in ex.map(tiers_of_shard, paths):          # in shard order
            stats += s
            for t in tiers:
                for r in out[t]:
                    if r["id"] in skip:
                        stats["written on already"] += 1
                        continue
                    g = group_of(r["source"], groups)
                    if g is None:
                        stats["other sources"] += 1
                        continue
                    row = {k: r[k] for k in FIELDS} if args.from_start else r
                    files[(t, g)].write(json.dumps(row, ensure_ascii=False) + "\n")
                    counts[(t, g)] += 1
    for f in files.values():
        f.close()
    with open(args.out + ".tmp", "wb") as dst:
        for t in tiers:
            for g in range(len(groups)):
                with open(parts[(t, g)], "rb") as src:
                    shutil.copyfileobj(src, dst, 16 << 20)
                os.remove(parts[(t, g)])
    os.replace(args.out + ".tmp", args.out)
    print(f"{len(paths)} shards, {stats['problems']:,} problems: {stats['solved']:,} with a correct finished sample, "
          f"{stats['unsolved, some cut']:,} without one but with a cut sample, {stats['unsolved, none cut']:,} with neither")
    if skip:
        print(f"left out: {stats['written on already']:,} rows written on already ({len(skip):,} problems in "
              f"{', '.join(args.skip)})")
    if args.sources:
        print(f"left out: {stats['other sources']:,} rows of other sources")
    print(f"wrote {sum(counts.values()):,} rows to {args.out}: " + ", ".join(
        f"tier {t} {sum(counts[(t, g)] for g in range(len(groups))):,}" for t in tiers))
    if args.sources:
        print("  in order: " + ", ".join(f"{groups[g]}* {sum(counts[(t, g)] for t in tiers):,}" for g in range(len(groups))))


def group_of(source: str, prefixes: list[str]) -> int | None:
    """The index of the first prefix the source starts with, or None."""
    return next((i for i, p in enumerate(prefixes) if source.startswith(p)), None)


def done_ids(directories: list[str]) -> set[str]:
    """The problem ids in the graded shards of these directories (gen_corpus output)."""
    ids: set[str] = set()
    for d in directories:
        paths = [p for p in glob.glob(os.path.join(d, "shard_*.jsonl.gz")) if ".raw." not in p]
        if not paths:
            raise SystemExit(f"--skip {d}: no graded shards there")
        for p in paths:
            with gzip.open(p, "rt") as f:
                ids.update(json.loads(line)["id"] for line in f)
    return ids


if __name__ == "__main__":
    main()
