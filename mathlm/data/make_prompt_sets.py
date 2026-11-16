"""Write the OPD prompt set and an SFT val split: {problem, answer, source} from GSM8K + MATH train.

    python -m mathlm.data.make_prompt_sets --out data/sft
    -> data/sft/prompts_train.jsonl   (OPD prompts; answers let opd.py log sample accuracy)
       data/sft/problems_val.jsonl    (held-out problems for scripts that need a val split)
"""
from __future__ import annotations

import argparse
import os
import random

from .problem_sets import load_problems, write_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/sft")
    ap.add_argument("--sets", nargs="+", default=["gsm8k", "math"])
    ap.add_argument("--val-frac", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rows = []
    for name in args.sets:
        rows += [{"problem": r["problem"], "answer": r["answer"], "source": r["source"]} for r in load_problems(name, "train")]
    random.Random(args.seed).shuffle(rows)
    n_val = int(len(rows) * args.val_frac)
    os.makedirs(args.out, exist_ok=True)
    write_jsonl(os.path.join(args.out, "problems_val.jsonl"), rows[:n_val])
    write_jsonl(os.path.join(args.out, "prompts_train.jsonl"), rows[n_val:])
    print(f"{len(rows) - n_val} train prompts, {n_val} val problems -> {args.out}")


if __name__ == "__main__":
    main()
