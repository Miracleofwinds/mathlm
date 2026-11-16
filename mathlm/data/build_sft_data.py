"""Build the two SFT sets of the main student (2026-11-08). Both share one val file, so the two runs report the same val/<source>.

    python -m mathlm.data.build_sft_data --release mathlm_qwen_full_20261101/sft

data/sft_m: GSM8K and MATH train reference solutions as {problem, solution, source}; sft.py appends the boxed instruction, as
    run_eval's chat mode asks. GSM8K loses its calculator notes (<<48/2=24>>) and its "#### 72" becomes "The answer is
    \\boxed{72}."; every MATH solution already ends in a \\boxed answer. 250 of each are held out for val.
data/sft_c: sft_m's train rows plus the release's SFT rows as {messages, source}: single turns (source "release") and tutoring
    dialogues with their system prompt (source "dialogue"), rendered as they are with no instruction. Their answers never use
    \\boxed and write math in plain text, so the instruction is what tells the two styles apart.
val (both): the held-out references plus the release's val rows.

Overlap with the evals: GSM8K train and MATH train are disjoint from GSM8K test and MATH-500 by construction, and no GSM8K test
or MATH-500 problem has half its 13-word shingles in the release's user turns (checked 2026-11-08). GSM8K and MATH come through
problem_sets.load_problems, so they need the HF cache or a connection.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re

from .problem_sets import load_problems, read_jsonl, write_jsonl


def gsm8k_solution(solution: str, answer: str) -> str:
    """GSM8K's worked solution without its calculator notes, ending in a boxed answer."""
    body = re.sub(r"<<[^>]*>>", "", solution.split("####")[0]).strip()
    return f"{body}\nThe answer is \\boxed{{{answer}}}."


def reference_rows() -> dict[str, list[dict]]:
    return {"gsm8k": [{"problem": r["problem"], "solution": gsm8k_solution(r["solution"], r["answer"]), "source": "gsm8k"}
                      for r in load_problems("gsm8k", "train")],
            "math": [{"problem": r["problem"], "solution": r["solution"].strip(), "source": "math"}
                     for r in load_problems("math", "train")]}


def release_rows(path: str) -> list[dict]:
    out = []
    for r in read_jsonl(path):
        single = [m["role"] for m in r["messages"]] == ["user", "assistant"]
        out.append({"messages": r["messages"], "source": "release" if single else "dialogue", "sample_id": r.get("sample_id")})
    return out


def counts(rows: list[dict]) -> dict[str, int]:
    out: dict[str, int] = {}
    for r in rows:
        out[r["source"]] = out.get(r["source"], 0) + 1
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--release", required=True, help="the release's sft directory, with train.jsonl and val.jsonl")
    ap.add_argument("--out", default="data", help="writes <out>/sft_m and <out>/sft_c")
    ap.add_argument("--val-per-set", type=int, default=250, help="reference rows held out from each of GSM8K and MATH")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    ref_train, ref_val = [], []
    for rows in reference_rows().values():
        held = set(rng.sample(range(len(rows)), args.val_per_set))
        ref_val += [r for i, r in enumerate(rows) if i in held]
        ref_train += [r for i, r in enumerate(rows) if i not in held]
    rel_train = release_rows(os.path.join(args.release, "train.jsonl"))
    val = ref_val + release_rows(os.path.join(args.release, "val.jsonl"))

    for name, train in (("sft_m", ref_train), ("sft_c", ref_train + rel_train)):
        d = os.path.join(args.out, name)
        os.makedirs(d, exist_ok=True)
        write_jsonl(os.path.join(d, "train.jsonl"), train)
        write_jsonl(os.path.join(d, "val.jsonl"), val)
        meta = {"built_by": "python -m mathlm.data.build_sft_data", "release": os.path.normpath(args.release),
                "seed": args.seed, "train": counts(train), "val": counts(val)}
        with open(os.path.join(d, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        print(f"{d}: train {meta['train']}, val {meta['val']}")


if __name__ == "__main__":
    main()
