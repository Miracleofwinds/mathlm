"""Compare two run_eval results on the same problems, pair by pair.

    python -m mathlm.eval.compare_runs results/sft_m_545m/dev_chat.json results/midtrain2_545m/dev_chat.json
    python -m mathlm.eval.compare_runs check/hf/stage2_dev_chat.json check/vllm/stage2_dev_chat.json --min-solved-again 0.6

Prints each run's accuracy, how many problems only one of them solved with a two-sided sign test on those, how many of
A's solved problems B solves as well, and how alike the outputs are: the share with the same extracted answer and the
share that is the same text. With --min-solved-again the exit status is 1 when B solves fewer than that share of the
problems A solved.

That is the check that one model computes the same thing in two engines (transformers and vLLM, both greedy). The share
of equal answers does not serve for it: rounding alone changes too many. The midtrain2 student on 60 dev problems on one
Mac, in fp32 and again in bf16, gave the same answer on 62% and the same text on 33%. The answers that changed are on
problems the model does not solve (8 of 29 stayed); of the 31 it solved in fp32 it solved 29 again. Another model on the
same problems (SFT-M) solved 8 of those 31, and a model loaded wrongly solves none.
"""
from __future__ import annotations

import argparse
import json
from math import comb


def compare(a: list[dict], b: list[dict]) -> dict:
    if [r["problem"] for r in a] != [r["problem"] for r in b]:
        raise SystemExit("the two files do not hold the same problems in the same order")
    n = len(a)
    only_a = sum(x["correct"] and not y["correct"] for x, y in zip(a, b))
    only_b = sum(y["correct"] and not x["correct"] for x, y in zip(a, b))
    k, m = min(only_a, only_b), only_a + only_b
    both = sum(x["correct"] and y["correct"] for x, y in zip(a, b))
    return {"n": n, "correct_a": both + only_a, "correct_b": both + only_b, "both": both, "only_a": only_a, "only_b": only_b,
            "solved_again": both / max(1, both + only_a),
            "sign_test_p": min(1.0, 2 * sum(comb(m, i) for i in range(k + 1)) / 2 ** m),
            "same_answer": sum(x["pred"] == y["pred"] for x, y in zip(a, b)) / max(1, n),
            "same_text": sum(x["output"] == y["output"] for x, y in zip(a, b)) / max(1, n)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a", help="a run_eval result file, TASK_MODE.json")
    ap.add_argument("b")
    ap.add_argument("--min-solved-again", type=float, default=0,
                    help="exit 1 when B solves fewer than this share of the problems A solved")
    args = ap.parse_args()
    runs = []
    for path in (args.a, args.b):
        with open(path) as f:
            runs.append(json.load(f))
    c = compare(runs[0]["records"], runs[1]["records"])
    n = max(1, c["n"])
    for name, run, key in (("A", runs[0], "correct_a"), ("B", runs[1], "correct_b")):
        print(f"{name} {run['summary']['tag']}: {c[key]}/{c['n']} = {c[key] / n:.1%}")
    print(f"both {c['both']}, only A {c['only_a']}, only B {c['only_b']}; sign test on those p = {c['sign_test_p']:.2g}")
    print(f"B solves {c['both']} of the {c['correct_a']} that A solves ({c['solved_again']:.1%}); "
          f"same answer {c['same_answer']:.1%}, same text {c['same_text']:.1%}")
    if c["solved_again"] < args.min_solved_again:
        raise SystemExit(f"FAILED: B solves fewer than {args.min_solved_again:.0%} of the problems A solves")


if __name__ == "__main__":
    main()
