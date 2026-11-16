"""Problems for comparing two teachers on the same ground: a random sample of the problems that earlier generation runs
already did, with their rows as those runs read them, for another teacher to write on (gen_corpus.py; JOB=pilot9b in
scripts/colab_gen_start.py). mathlm/data/compare_teachers.py then sets the two teachers' samples side by side.

    python -m mathlm.data.build_pilot --runs data/corpus/qwen35_4b_new/out:5000 data/corpus/qwen35_4b_tail/out:5000 \\
        --out data/pool_new/pilot9b.jsonl
    gzip -c data/pool_new/pilot9b.jsonl > ~/pilot9b.jsonl.gz                 # what scripts/colab_gen_watch.sh uploads
    -> rows {id, problem, answer, source, ...}: the problem's fields as the run's graded shards carry them (WebInstruct's
       rel_tol, answer_type and difficulty among them), without what was generated, in random order

A random sample of a run's problems has its sources in the run's proportions, and the file is shuffled, so any first part
of it is a fair sample of the whole: the pilot can stop after a fixed time (HOURS) and compare the shards it finished.

The first pilot (2026-11-12) asks whether Qwen3.5-9B gives more training tokens per GPU hour than the 4B on the problems the
corpus still lacks: WebInstruct (JOB=new, 2 samples each by the 4B) and tail (one each), half and half.
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import random
from collections import Counter

from .problem_sets import write_jsonl

# what gen_corpus wrote (its GENERATED, and the sample's number), and what a continuation row carries besides the problem
DROP = {"sample", "solution", "pred", "correct", "new_tokens", "finish", "cont_tokens", "loop_at", "enum_at",
        "prefix", "prefix_tokens", "tier"}


def problems_of(directory: str) -> dict[str, dict]:
    """The problems of a run's graded shards, in shard order, each once, with the fields of its problem row."""
    paths = sorted(p for p in glob.glob(os.path.join(directory, "shard_*.jsonl.gz")) if ".raw." not in os.path.basename(p))
    if not paths:
        raise SystemExit(f"no graded shards in {directory}")
    out: dict[str, dict] = {}
    for p in paths:
        with gzip.open(p, "rt") as f:
            for line in f:
                r = json.loads(line)
                if r["id"] not in out:
                    out[r["id"]] = {k: v for k, v in r.items() if k not in DROP}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True,
                    help="DIR:N, a directory of graded shards (gen_corpus output) and how many of its problems to take")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    rows: list[dict] = []
    taken: set[str] = set()
    for spec in args.runs:
        directory, sep, n = spec.rpartition(":")
        if not sep or not directory or not n.isdigit():
            raise SystemExit(f"--runs {spec!r}: write DIR:N")
        problems = problems_of(directory)
        ids = [i for i in problems if i not in taken]
        if int(n) > len(ids):
            raise SystemExit(f"--runs {spec}: only {len(ids):,} problems there")
        take = rng.sample(ids, int(n))
        taken.update(take)
        rows += [problems[i] for i in take]
        by = Counter(problems[i]["source"] for i in take)
        print(f"{directory}: {len(take):,} of its {len(problems):,} problems; "
              + ", ".join(f"{s} {c:,}" for s, c in by.most_common(8)) + (", ..." if len(by) > 8 else ""))
    rng.shuffle(rows)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    write_jsonl(args.out, rows)
    print(f"wrote {len(rows):,} problems to {args.out}")


if __name__ == "__main__":
    main()
