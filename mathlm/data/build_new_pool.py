"""Build a pool of new problems, outside data/pool, for the teacher to write solutions to: WebInstruct-verified's questions
whose answer can be checked. Other sources (Big-Math, which is gated on the hub) can be added the same way.

    python -m mathlm.data.build_new_pool --webinstruct data/raw/webinstruct_verified/train-00000-of-00001.parquet \\
        --existing data/pool --out data/pool_new/webinstruct.jsonl
    python -m mathlm.data.build_new_pool --webinstruct data/raw/webinstruct_verified/train-00000-of-00001.parquet \\
        --existing data/pool --exclude data/pool_new/webinstruct.jsonl --expressions --out data/pool_new/webinstruct_expr.jsonl
    -> rows {id, problem, answer, source, rel_tol, answer_type, difficulty}, in random order; counts in *.meta.json

TIGER-Lab/WebInstruct-verified (Apache-2.0; read from its train parquet, revision in data/raw/webinstruct_verified/
SOURCE.txt): about 229k questions from the web in mathematics, physics, chemistry, business, finance, economics and more,
each with a short answer that a model checked. Its answers carry units, currency and rounding ('$109,475.64', '-10.0 m/s',
'1.9 * 10^6 years'), so by default only answers of a numeric type (decimal, integer, percentage, fraction, expression)
that problem_sets.parse_number reads as exactly one number are kept, and the solutions are graded as numbers: within 1%
for the decimal and percentage types (rel_tol 0.01), exactly for the others (1e-6). The rest (multiple choice, true/false,
strings, lists, matrices, most expressions) cannot be checked as numbers and is left out.

--expressions keeps instead the answers of the expression type that are not one number (40,520 of them), as far as
math-verify can check them (checkable_expression): one closed-form expression, set, interval or tuple, or one equation,
of at most 80 characters and 3 unknowns, with no words of text, integrals, limits, sums, inequalities, arrows or
plus-minus, and none of the plain-text forms that math-verify, which reads LaTeX, takes another way ('1/2 x^2' is
1/(2x^2) to it, 'ln(2x)' is l*n*2*x); it must read the answer, find it equal to itself and find it not equal to itself
plus one (an answer it reads only in part, such as a chemical equation, fails that). A constant of integration at the
end is left out, as problem_sets.is_correct leaves it out of both sides. The answer is kept without the $ signs and
{eq} markup around it, with rel_tol 0, so is_correct grades solutions against it with math-verify, which the Colab jobs
install. --exclude names problems files whose questions are not taken again: the numeric pool, for this one.

The question's {eq}...{/eq} markup (from Study.com) becomes $...$. A question is dropped when its normalized text is in the
existing pool (any split) or was seen already, when it shares a 13-word n-gram with GSM8K test or MATH-500, when it points
at a figure or table it does not contain, or when it is shorter than 20 characters. Ids are the pool's (a hash of the
normalized text), so the two never collide.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from .build_prompt_pool import key
from .decontam import Decontaminator
from .problem_sets import drop_constant, parse_number, read_jsonl, write_jsonl

REL_TOL = {"Float": 0.01, "Percentage": 0.01}           # every other kept type: 1e-6
NUMERIC_TYPES = ("Float", "Integer", "Percentage", "Fraction", "Expression")   # a lone number of another type (Boolean,
                                                                               # Multiple Choice, ...) may be a label
FIGURE = re.compile(r"\b(?:shown|given|depicted|illustrated|pictured)\s+(?:in|on|by)\s+the\s+(?:figure|diagram|image|picture|"
                    r"graph|table|chart|drawing)\b|\bthe\s+(?:figure|diagram|picture|graph|chart|drawing|table)\s+(?:below|above)\b"
                    r"|\b(?:see|refer to)\s+(?:the\s+)?(?:figure|diagram|fig\.)", re.IGNORECASE)
EQ = re.compile(r"\{/?eq\}")
# --expressions: answers math-verify cannot check
MAX_EXPRESSION_CHARS = 80
MAX_UNKNOWNS = 3
WORD = re.compile(r"[A-Za-z]{3,}")
LATEX_WORDS = {   # LaTeX commands and function names, not words of text
    "frac", "dfrac", "tfrac", "sqrt", "left", "right", "cdot", "times", "div", "sin", "cos", "tan", "cot", "sec", "csc",
    "arcsin", "arccos", "arctan", "sinh", "cosh", "tanh", "log", "exp", "pi", "infty", "alpha", "beta", "gamma", "delta",
    "epsilon", "varepsilon", "zeta", "eta", "theta", "vartheta", "iota", "kappa", "lambda", "rho", "sigma", "tau", "phi",
    "varphi", "chi", "psi", "omega", "Gamma", "Delta", "Theta", "Lambda", "Sigma", "Phi", "Psi", "Omega", "mathrm", "mathbf",
    "displaystyle", "hat", "bar", "vec", "binom", "dots", "cdots", "ldots", "circ", "quad", "qquad", "begin", "end",
    "pmatrix", "bmatrix", "matrix", "array", "big", "Big", "bigg", "Bigg", "prime"}
UNCHECKABLE = re.compile(r"\\(?:int|iint|oint|lim|sum|prod|forall|exists|in|notin|subset|subseteq|supset|Rightarrow|"
                         r"Leftarrow|Leftrightarrow|iff|implies|to|mapsto|approx|sim|pm|mp|le|leq|ge|geq|neq|ne|lt|gt|text|"
                         r"textrm|mbox|operatorname)(?![A-Za-z])|->|=>|[<>→≤≥≈±∫∑]")
# plain-text math that math-verify's LaTeX reading gets wrong: '1/2 x^2' is 1/(2x^2) to it, '1/3e^{-t}' 1/(3e^{-t}),
# 'ln(2x)' l*n*2*x, '3/4 pi' 3/(4ip), 'e^2x' x*e^2, so a teacher writing the same in LaTeX would be graded wrong
AMBIGUOUS = re.compile(r"(?<![\\A-Za-z])(?:ln|log|sin|cos|tan|cot|sec|csc|sinh|cosh|tanh|arcsin|arccos|arctan|exp|pi)"
                       r"(?![A-Za-z])|/\s*(?:\d+(?:\.\d+)?|[A-Za-z])\s*[A-Za-z(\\]|\^\s*-?\d+(?:\.\d+)?\s*[A-Za-z(]|\^\s*-")


def normalize_answer(answer: str) -> str:
    """An answer without the {eq} markup and the $ signs around it."""
    a = EQ.sub("", answer).strip()
    while len(a) > 1 and a[0] == "$" and a[-1] == "$":
        a = a[1:-1].strip()
    return a


def checkable_expression(answer: str) -> bool:
    """Whether math-verify can grade solutions against this expression answer (see the module docstring)."""
    a = drop_constant(normalize_answer(answer))              # as is_correct compares it
    if not a or len(a) > MAX_EXPRESSION_CHARS or a.count("=") > 1 or UNCHECKABLE.search(a) or AMBIGUOUS.search(a):
        return False
    if any(w not in LATEX_WORDS for w in WORD.findall(a)):
        return False
    from math_verify import parse, verify

    try:
        gold = parse(f"\\boxed{{{a}}}", parsing_timeout=5)
        if not gold or isinstance(gold[0], str) or type(gold[0]).__name__ in ("And", "Or", "Not", "BooleanTrue",
                                                                               "BooleanFalse"):
            return False
        if len(getattr(gold[0], "free_symbols", ())) > MAX_UNKNOWNS:
            return False
        same = verify(gold, parse(f"\\boxed{{{a}}}", parsing_timeout=5), timeout_seconds=5)
        off = verify(gold, parse(f"\\boxed{{{a}+1}}", parsing_timeout=5), timeout_seconds=5)
    except Exception:
        return False
    return bool(same) and not off


def webinstruct_rows(path: str):
    import pyarrow.parquet as pq

    d = pq.read_table(path, columns=["id", "question", "answer", "answer_type", "category", "difficulty"]).to_pydict()
    for i in range(len(d["id"])):
        yield {k: d[k][i] for k in d}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--webinstruct", required=True, help="WebInstruct-verified's train parquet file")
    ap.add_argument("--existing", default="data/pool", help="the pool whose problems are not taken again (all its *.jsonl)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude", nargs="*", default=[], help="problems files (jsonl) whose problems are not taken again")
    ap.add_argument("--expressions", action="store_true",
                    help="keep the expression answers that are not one number but that math-verify can check")
    ap.add_argument("--ngram", type=int, default=13)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2), help="for --expressions' checks")
    args = ap.parse_args()

    seen = set()
    for p in sorted(glob.glob(os.path.join(args.existing, "*.jsonl"))) + list(args.exclude):
        seen.update(r["id"] for r in read_jsonl(p))
    print(f"{len(seen):,} problems in {', '.join([args.existing, *args.exclude])}", flush=True)
    rows = list(webinstruct_rows(args.webinstruct))
    checkable: dict[int, bool] = {}
    if args.expressions:
        todo = [i for i, r in enumerate(rows) if r["answer_type"] == "Expression" and parse_number(r["answer"]) is None]
        answers = [rows[i]["answer"] for i in todo]
        if args.workers > 1:
            with ProcessPoolExecutor(args.workers) as ex:
                checkable = dict(zip(todo, ex.map(checkable_expression, answers, chunksize=64)))
        else:
            checkable = dict(zip(todo, map(checkable_expression, answers)))
    dec = Decontaminator(args.ngram, ("gsm8k", "math500"))
    stats: Counter = Counter()
    kept_by: Counter = Counter()
    out = []
    for i, r in enumerate(rows):
        stats["read"] += 1
        if args.expressions:
            if r["answer_type"] != "Expression":
                stats[f"answer type {r['answer_type']}"] += 1
                continue
            if i not in checkable:
                stats["answer is one number (in the numeric pool)"] += 1
                continue
            if not checkable[i]:
                stats["an expression math-verify cannot check"] += 1
                continue
            answer, rel_tol = normalize_answer(r["answer"]), 0.0
        else:
            if r["answer_type"] not in NUMERIC_TYPES:
                stats[f"answer type {r['answer_type']}"] += 1
                continue
            if parse_number(r["answer"]) is None:
                stats[f"answer is not one number ({r['answer_type']})"] += 1
                continue
            answer, rel_tol = r["answer"].strip(), REL_TOL.get(r["answer_type"], 1e-6)
        q = EQ.sub("$", r["question"]).strip()
        if len(q) < 20:
            stats["question shorter than 20 characters"] += 1
            continue
        if FIGURE.search(q):
            stats["points at a figure or table"] += 1
            continue
        k = key(q)
        if k in seen:
            stats["in the pool already, or seen twice"] += 1
            continue
        seen.add(k)
        if dec.is_contaminated(q):
            stats["shares a 13-gram with GSM8K test or MATH-500"] += 1
            continue
        stats["kept"] += 1
        kept_by[(r["answer_type"], r["category"])] += 1
        out.append({"id": k, "problem": q, "answer": answer, "source": f"webinstruct/{r['category']}",
                    "rel_tol": rel_tol, "answer_type": r["answer_type"], "difficulty": r["difficulty"]})
    random.Random(args.seed).shuffle(out)        # any first part of the file is a fair sample, should a run stop early
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    write_jsonl(args.out, out)
    by_type: Counter = Counter()
    by_category: Counter = Counter()
    for (t, c), n in kept_by.items():
        by_type[t] += n
        by_category[c] += n
    meta = {"args": vars(args), "counts": dict(stats), "kept_by_answer_type": dict(by_type.most_common()),
            "kept_by_category": dict(by_category.most_common())}
    with open(os.path.splitext(args.out)[0] + ".meta.json", "w") as f:
        json.dump(meta, f, indent=1)
    for k, v in stats.items():
        print(f"  {k:48} {v:9,}")
    print("  kept by answer type: " + ", ".join(f"{t} {n:,}" for t, n in by_type.most_common()))
    print("  kept by category:    " + ", ".join(f"{c} {n:,}" for c, n in by_category.most_common()))


if __name__ == "__main__":
    main()
