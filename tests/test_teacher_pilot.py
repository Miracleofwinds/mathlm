"""build_pilot and compare_teachers: the pilot's problems are a sample of earlier runs with their problem fields, and the
comparison counts tokens, usable documents, speeds and paired solves as its docstring says.

    python -m tests.test_teacher_pilot        seconds, with the student tokenizer and made-up runs (or pytest)
"""
import gzip
import json
import os
import sys
import tempfile

from transformers import AutoTokenizer

from mathlm.chat import MATH_INSTRUCTION, format_example
from mathlm.data import build_pilot, compare_teachers

TOKENIZER = "tokenizer/qwen38-math96k"


def row(pid, k, source, solution, correct=True, finish="stop", new_tokens=100, **extra):
    return {"id": pid, "sample": k, "problem": f"What is {pid} times one?", "answer": "1", "source": source, **extra,
            "solution": solution, "pred": "1", "correct": correct, "new_tokens": new_tokens, "finish": finish}


def write_run(d, rows, log_lines=(), teacher="Qwen/Qwen3.5-4B"):
    os.makedirs(os.path.join(d, "out"), exist_ok=True)
    with gzip.open(os.path.join(d, "out", "shard_00000.jsonl.gz"), "wt") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with gzip.open(os.path.join(d, "out", "shard_00001.raw.jsonl.gz"), "wt") as f:          # not graded yet: left out
        f.write(json.dumps(row("raw", 0, "x/y", "\\boxed{1}")) + "\n")
    with open(os.path.join(d, "out", "shard_00000.done"), "w") as f:
        json.dump({"teacher": teacher}, f)
    with open(os.path.join(d, "gen_s.log"), "w") as f:
        f.write("INFO something else\n" + "".join(line + "\n" for line in log_lines))


def stream(n, rate, h):
    return f"stream: {n:,} samples in vLLM; {rate:,} tokens/s over the last 5 min; {h:.2f} h in; ended so far: stop 1"


def run_build(argv):
    old = sys.argv
    sys.argv = ["build_pilot", *argv]
    try:
        build_pilot.main()
    finally:
        sys.argv = old


def stops_with(text, fn, *args):
    try:
        fn(*args)
    except SystemExit as e:
        assert text in str(e), e
    else:
        raise AssertionError(f"did not stop with {text!r}")


def test_build_pilot():
    with tempfile.TemporaryDirectory() as d:
        web, tail = os.path.join(d, "web"), os.path.join(d, "tail")
        extra = {"rel_tol": 0.01, "answer_type": "Float", "difficulty": "University"}
        write_run(web, [row(f"w{i}", k, "webinstruct/Physics", f"w{i}/{k} \\boxed{{1}}", **extra)
                        for i in range(10) for k in range(2)])
        write_run(tail, [row(f"t{i}", 0, "numina/cn_k12", f"t{i} \\boxed{{1}}") for i in range(10)])
        out = os.path.join(d, "pilot.jsonl")
        run_build(["--runs", f"{web}/out:4", f"{tail}/out:3", "--out", out])
        rows = [json.loads(line) for line in open(out)]
        assert len(rows) == 7 and len({r["id"] for r in rows}) == 7
        assert sum(r["id"].startswith("w") for r in rows) == 4 and sum(r["id"].startswith("t") for r in rows) == 3
        for r in rows:
            assert not {"solution", "pred", "correct", "new_tokens", "finish", "sample"} & set(r)
            assert {"id", "problem", "answer", "source"} <= set(r)
            assert (r["rel_tol"], r["answer_type"]) == (0.01, "Float") if r["id"].startswith("w") else "rel_tol" not in r
        again = os.path.join(d, "again.jsonl")
        run_build(["--runs", f"{web}/out:4", f"{tail}/out:3", "--out", again])
        assert open(out).read() == open(again).read()
        stops_with("only 10 problems", run_build, ["--runs", f"{web}/out:11", "--out", again])
        stops_with("write DIR:N", run_build, ["--runs", f"{web}/out", "--out", again])


def test_compare_teachers():
    tok = AutoTokenizer.from_pretrained(TOKENIZER)

    def doc_len(pid, solution):
        return len(tok("".join(format_example(f"What is {pid} times one?", solution, MATH_INSTRUCTION)),
                       add_special_tokens=False)["input_ids"]) + 1

    with tempfile.TemporaryDirectory() as d:
        web, tail, pilot = (os.path.join(d, n) for n in ("web", "tail", "pilot"))
        write_run(web, [row("a", 0, "webinstruct/Physics", "Add one: \\boxed{1}", new_tokens=100),
                        row("a", 1, "webinstruct/Physics", "It is \\boxed{2}", correct=False, new_tokens=300),
                        row("b", 0, "webinstruct/Physics", "again and again", correct=False, finish="loop", new_tokens=1000),
                        row("b", 1, "webinstruct/Physics", "Hmm, wait.</think>So \\boxed{1}", new_tokens=600)],
                  [stream(1536, 13000, 0.08), stream(1536, 10000, 0.33), stream(1535, 10000, 0.58), stream(1536, 8000, 1.0),
                   stream(1536, 8000, 1.5), stream(1536, 8000, 2.0), stream(900, 5000, 2.1)])
        write_run(tail, [row("c", 0, "numina/cn_k12", "c is \\boxed{1}", new_tokens=200),
                         row("d", 0, "numina/cn_k12", "d is \\boxed{3}", correct=False, new_tokens=400)],
                  [stream(1536, 9000, 0.08), stream(1536, 6000, 0.5), stream(1536, 5000, 1.0), stream(1536, 5000, 2.0)])
        write_run(pilot, [row("a", 0, "webinstruct/Physics", "One more: \\boxed{1}", new_tokens=80),
                          row("b", 0, "webinstruct/Physics", "b plus nothing: \\boxed{1}", new_tokens=120),
                          row("c", 0, "numina/cn_k12", "c is \\boxed{4}", correct=False, new_tokens=300),
                          row("d", 0, "numina/cn_k12", "Let me think.</think>It is one.", new_tokens=500),
                          row("x", 0, "numina/cn_k12", "x: \\boxed{1}", new_tokens=50)],
                  [stream(1536, 9000, 0.08), stream(1536, 4000, 0.33), stream(1536, 4000, 0.58), stream(700, 3000, 0.8)],
                  teacher="Qwen/Qwen3.5-9B")
        res = compare_teachers.compare(pilot, [web, tail], TOKENIZER, 9.0)

        assert res["unmatched_problems"] == 1 and res["pilot"]["teacher"] == "Qwen/Qwen3.5-9B"
        w, t = res["kinds"]["web"], res["kinds"]["tail"]
        u_web = doc_len("a", "Add one: \\boxed{1}") + doc_len("b", "So \\boxed{1}")        # b: only the part after </think>
        assert w["reference"]["samples"] == 4 and w["reference"]["tokens_per_sample"] == 500
        assert (w["reference"]["correct"], w["reference"]["loop"], w["reference"]["think"]) == (0.5, 0.25, 0.25)
        assert w["reference"]["think_tokens"] == 0.3 and w["reference"]["usable_per_sample"] == u_web / 4
        assert w["reference_speed"] == {"window": 10000, "long_run": 8000}
        assert t["reference_speed"] == {"window": 6000, "long_run": 5000}
        u_pilot = doc_len("a", "One more: \\boxed{1}") + doc_len("b", "b plus nothing: \\boxed{1}")   # d: no boxed after it
        assert w["pilot"]["usable_per_sample"] == u_pilot / 2 and t["pilot"]["usable_per_sample"] == 0
        assert t["pilot"]["correct"] == 0.5 and t["pilot"]["think"] == 0.5

        p, r, x = res["all"]["pilot"], res["all"]["reference"], res["all"]["pilot_over_reference"]
        assert p["samples"] == 4 and r["tokens"] == 2 * 500 + 2 * 300
        assert abs(r["hours"] * 3600 - (1000 / 8000 + 600 / 5000)) < 1e-12              # each kind at its own speed
        ref_speed = 1600 / (1000 / 8000 + 600 / 5000)
        assert abs(r["speed"] - ref_speed) < 1e-6 and abs(r["speed_in_window"] - 1600 / (1000 / 10000 + 600 / 6000)) < 1e-6
        assert p["speed"] == 4000 and p["speed_all_full_lines"] == 4000 and abs(x["speed"] - 4000 / ref_speed) < 1e-12
        assert abs(p["hours"] * 3600 - 1000 / 4000) < 1e-12
        u_ref = 2 * u_web / 4 + 2 * doc_len("c", "c is \\boxed{1}") / 2
        assert abs(r["usable"] - u_ref) < 1e-9 and abs(p["usable_per_hour"] - u_pilot / p["hours"]) < 1e-6
        assert res["paired_first_samples"] == {"both": 1, "pilot only": 2, "reference only": 1}
        compare_teachers.show(res)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"{name}: ok")
