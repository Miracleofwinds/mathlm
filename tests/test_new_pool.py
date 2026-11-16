"""build_new_pool's two pools (one-number answers, and the expressions math-verify can check) and how is_correct grades
expression answers, with and without a constant of integration.

    python -m tests.test_new_pool        seconds, with a made-up parquet file (or pytest); needs math-verify
"""
import json
import os
import sys
import tempfile

from mathlm.data import build_new_pool
from mathlm.data.problem_sets import is_correct

KEEP = [r"\frac{3 \sqrt{6955}}{16}", r"\frac{2}{3}\pi\sqrt{3}", "(6, 6, 0)", "x+7y-5z=0", r"$y(t) = \frac{1}{4} - \frac{1}{3}e^{-t}$",
        r"\frac{x}{2}\sqrt{x^2+4}+2\ln(x+\sqrt{x^2+4})+C"]                  # the constant is left out, as when grading
DROP = ["1/2 x^2 ln(2x) -  1/4 x^2",                     # math-verify reads it as 1/(2x^2) * l*n*2x - ...
        "y(t)=1/4-1/3e^{-t}+1/12e^{-4t}",                # 1/(3e^{-t})
        "e^2x", "3/4 pi", "sin(x)/x",                    # x*e^2, 3/(4ip), i*s*n(x)/x
        "N_2 + 2O_2 -> 2NO_2", "square root of the proportion of individuals displaying the recessive trait",
        r"\beta=\lambda L/d",                            # four unknowns
        r"\int_0^1 x\,dx", "x > 2", r"\pm\sqrt{2}", "a = b = c", "x" * 81]


def test_checkable_expressions():
    for a in KEEP:
        assert build_new_pool.checkable_expression(a), a
    for a in DROP:
        assert not build_new_pool.checkable_expression(a), a
    assert build_new_pool.normalize_answer("$$x^2$$") == "x^2" and build_new_pool.normalize_answer("{eq}x{/eq}") == "x"


def test_grading_expressions():
    same = [(r"\frac{2}{3}\pi\sqrt{3}", r"\frac{2\pi}{\sqrt{3}}"), ("x+7y-5z=0", "-x - 7y + 5z = 0"), ("(6, 6, 0)", "(6,6,0)"),
            (r"\frac{x^2}{2}\ln(2x) - \frac{x^2}{4}", r"\frac{1}{2}x^{2}\ln(2x) - \frac{1}{4}x^2 + C"),
            (r"\frac{x}{2}\sqrt{x^2+4}+2\ln(x+\sqrt{x^2+4})+C", r"\frac{x\sqrt{x^2+4}}{2} + 2\ln\left(x+\sqrt{x^2+4}\right)")]
    for gold, pred in same:
        assert is_correct(pred, gold, 0.0), (gold, pred)
    for gold, pred in [(r"\frac{3\sqrt{6955}}{16}", "15.64"), ("(6, 6, 0)", "(6, 0, 6)"),
                       (r"\frac{x^2}{2}\ln(2x)", r"\frac{x^2}{2}\ln(2x) + x")]:
        assert not is_correct(pred, gold, 0.0), (gold, pred)
    assert is_correct("7.5%", "0.075", 0.01) and is_correct("1,250", "1250", 1e-6)       # numbers as before


def test_build_both_pools():
    import pyarrow as pa
    import pyarrow.parquet as pq

    class NoContamination:
        def __init__(self, *a, **k):
            pass

        def is_contaminated(self, text):
            return "contaminated" in text

    rows = [("a", "What is the derivative of x^2 sin x? Show the steps.", r"\frac{x^2}{2}+3x", "Expression"),
            ("b", "Integrate x ln(2x) with respect to x, step by step.", r"$\frac{x^2}{2}\ln(2x) - \frac{x^2}{4} + C$",
             "Expression"),
            ("c", "Solve for the antiderivative in plain text, please.", "1/2 x^2 ln(2x) - 1/4 x^2", "Expression"),
            ("d", "How fast is the car going after ten seconds?", "-10.0 m/s", "Float"),
            ("e", "What is two thirds of nine, as a fraction form?", r"\frac{18}{3}", "Expression"),
            ("f", "Which option is right, A or B or C or D?", "A", "Multiple Choice"),
            ("g", "A contaminated question with an expression answer here.", r"\sqrt{x}+\sqrt{y}", "Expression"),
            ("h", "What is the derivative of x^2 sin x? Show the steps.", r"\frac{x^{2}}{2}+3x", "Expression")]   # = a
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "train.parquet")
        pq.write_table(pa.table({"id": [r[0] for r in rows], "question": [r[1] for r in rows],
                                 "answer": [r[2] for r in rows], "answer_type": [r[3] for r in rows],
                                 "category": ["Mathematics"] * len(rows), "difficulty": ["University"] * len(rows)}), src)
        existing = os.path.join(d, "pool")
        os.makedirs(existing)
        open(os.path.join(existing, "train.jsonl"), "w").close()
        old_dec, old_argv = build_new_pool.Decontaminator, sys.argv
        build_new_pool.Decontaminator = NoContamination
        try:
            numeric = os.path.join(d, "numeric.jsonl")
            sys.argv = ["build_new_pool", "--webinstruct", src, "--existing", existing, "--out", numeric]
            build_new_pool.main()
            got = {r["answer"]: r for r in map(json.loads, open(numeric))}
            assert set(got) == {"-10.0 m/s", r"\frac{18}{3}"} and got["-10.0 m/s"]["rel_tol"] == 0.01
            expr = os.path.join(d, "expr.jsonl")
            sys.argv = ["build_new_pool", "--webinstruct", src, "--existing", existing, "--exclude", numeric,
                        "--expressions", "--workers", "1", "--out", expr]
            build_new_pool.main()
            got = [json.loads(line) for line in open(expr)]
            assert sorted(r["answer"] for r in got) == [r"\frac{x^2}{2}+3x", r"\frac{x^2}{2}\ln(2x) - \frac{x^2}{4} + C"]
            assert all(r["rel_tol"] == 0.0 and r["answer_type"] == "Expression" for r in got)
            meta = json.load(open(os.path.join(d, "expr.meta.json")))["counts"]
            assert meta["an expression math-verify cannot check"] == 1 and meta["in the pool already, or seen twice"] == 1
            assert meta["shares a 13-gram with GSM8K test or MATH-500"] == 1
            assert meta["answer is one number (in the numeric pool)"] == 1 and meta["kept"] == 2
        finally:
            build_new_pool.Decontaminator, sys.argv = old_dec, old_argv


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"{name}: ok")
