"""The fix set (data/fixset.py) on the CPU: where a loop began, which problems the slice takes, how gen_corpus's shards are
run and merged, and every stage with a fake generator, the buckets and both arms' rows coming out as the fakes were made to
give them.

    python -m tests.test_fixset

Seconds. Needs the student tokenizer (tokenizer/qwen38-math96k).
"""
import gzip
import json
import os
import random
import tempfile

from transformers import AutoTokenizer

from mathlm.chat import MATH_INSTRUCTION, format_prompt
from mathlm.data import fixset
from mathlm.data.fixset import FixConfig, STAGES, loop_cut, read_rows, run_stage
from mathlm.data.problem_sets import extract_prediction, is_correct

TOKENIZER = "tokenizer/qwen38-math96k"
LINE = "    $= (10+18+26+128+16+32+192)u^2 + 200u$\n"
HEAD = "Group the terms.\n\n*   $u^2$ terms:\n    $= (10+18+26+128+16+32+192)u^2 + (16+128+192)u$\n"


def tokenizer():
    return AutoTokenizer.from_pretrained(TOKENIZER)


def test_loop_cut():
    text = HEAD + LINE * 29 + LINE[:17]                 # stopped inside the 30th copy
    assert text[:loop_cut(text)] == HEAD + LINE, "the first copy is written, the second about to start"
    a, b = "Divide both sides by 25:\n\n", "Multiply both sides by 6:\n\n"
    two = "We solve it.\n\n" + (a + b) * 12
    assert two[:loop_cut(two)] == "We solve it.\n\n" + a + b, "a cycle of lines, cut where a line with text begins"
    inline = "The list is: " + "7, " * 200
    cut = loop_cut(inline)
    assert cut is not None and inline[cut:].lstrip().startswith("7,") and len(inline[:cut]) < 20
    assert loop_cut("Ha ha ha ha ha ha ha.") is None, "a short repeat is not a loop"
    prose = " ".join(f"Step {i}: we add {i} and {i + 1} to get {2 * i + 1}." for i in range(80))
    assert loop_cut(prose) is None, "a count goes on but never repeats verbatim"
    assert loop_cut(HEAD + LINE * 2) is None, "two copies are not enough"


def test_slice_takes_the_unused_positions():
    tok = tokenizer()
    with tempfile.TemporaryDirectory() as d:
        rows = [{"id": f"p{i:02d}", "problem": f"What is {i} + 1?", "answer": str(i + 1), "source": "s"} for i in range(50)]
        rows[7]["problem"] = "Add these. " + "1 + " * 400 + "1"           # too long a prompt
        rows[8]["answer"] = ""                                             # no answer: rl.py never sees it
        with open(os.path.join(d, "pool.jsonl"), "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        cfg = FixConfig(out_dir=os.path.join(d, "out"), problems=os.path.join(d, "pool.jsonl"), start=5, end=-10, heldout=10,
                        max_prompt_tokens=64)
        run_stage(cfg, "slice", tok=tok)
        kept = [r for r in rows if r["answer"]]
        order = list(range(len(kept)))
        random.Random(1).shuffle(order)
        fits = lambda r: len(tok(format_prompt(r["problem"], MATH_INSTRUCTION)).input_ids) <= 64  # noqa: E731
        want = [kept[i]["id"] for i in order[5:len(order) - 10] if fits(kept[i])]
        held = [kept[i]["id"] for i in order[len(order) - 10:] if fits(kept[i])]
        got = [r["id"] for r in read_rows(os.path.join(cfg.out_dir, "problems.jsonl"))]
        assert got == want and "p07" not in got and "p08" not in got
        assert [r["id"] for r in read_rows(os.path.join(cfg.out_dir, "heldout_b0.jsonl"))] == held
        assert not set(got) & set(held)


def test_gen_corpus_run_merges_shards_and_starts_over_on_new_rows():
    calls = []

    def fake_run(cmd, check):
        calls.append(cmd)
        work = cmd[cmd.index("--out-dir") + 1]
        rows = [json.loads(line) for line in open(cmd[cmd.index("--problems") + 1])]
        size = int(cmd[cmd.index("--shard-size") + 1])
        for s in range(0, len(rows), size):
            name = os.path.join(work, f"shard_{s // size:05d}")
            if os.path.exists(name + ".done"):
                continue
            with gzip.open(name + ".jsonl.gz", "wt") as f:
                f.writelines(json.dumps({**r, "solution": "x", "sample": 0}) + "\n" for r in rows[s:s + size])
            open(name + ".done", "w").write("{}")

    real = fixset.subprocess.run
    fixset.subprocess.run = fake_run
    try:
        with tempfile.TemporaryDirectory() as d:
            cfg = FixConfig(out_dir=d, shard_size=2)
            rows = [{"id": f"p{i}", "problem": "q", "answer": "1"} for i in range(5)]
            kw = dict(model="m", config="bf16_s16", n=1, temperature=0.0, top_p=1.0, max_new_tokens=8)
            out = fixset.gen_corpus_run(cfg, "greedy", rows, **kw)
            assert [r["id"] for r in out] == [r["id"] for r in rows] and len(os.listdir(os.path.join(d, "work", "greedy"))) == 8
            cmd = calls[-1]
            assert cmd[cmd.index("--temperature") + 1] == "0.0" and "--loop-guard" in cmd
            out = fixset.gen_corpus_run(cfg, "greedy", rows[:3], **kw)        # other rows: the old shards go
            assert [r["id"] for r in out] == ["p0", "p1", "p2"]
            assert sorted(f for f in os.listdir(os.path.join(d, "work", "greedy")) if f.startswith("shard_")) == \
                ["shard_00000.done", "shard_00000.jsonl.gz", "shard_00001.done", "shard_00001.jsonl.gz"]
    finally:
        fixset.subprocess.run = real


# --------------------------------------------------------------------------- a fake world for the whole pipeline
ANSWER = {f"p{i}": str(i + 10) for i in range(12)}
RIGHT = lambda pid, extra="": f"We work it out{extra}.\n\nSo the answer is \\boxed{{{ANSWER[pid]}}}."  # noqa: E731
WRONG = lambda pid: f"We guess.\n\nSo the answer is \\boxed{{{int(ANSWER[pid]) + 100}}}."  # noqa: E731
GREEDY = {
    "p0": (RIGHT("p0"), "stop"), "p1": (RIGHT("p1"), "stop"), "p2": (RIGHT("p2"), "stop"),
    "p3": (HEAD + LINE * 30, "loop"), "p4": (HEAD + LINE * 40, "length"),
    "p5": (WRONG("p5"), "stop"), "p6": (WRONG("p6"), "stop"), "p7": (WRONG("p7"), "stop"), "p8": (WRONG("p8"), "stop"),
    "p9": (" ".join(f"Case {i} gives {i * i}." for i in range(300)), "length"),
    "p10": (WRONG("p10"), "stop"), "p11": (WRONG("p11"), "stop"),
}
# per problem, the 4 samples: (solution, finish, enumerating)
SAMPLES = {
    "p4": [(RIGHT("p4"), "stop", False)],
    "p5": [(RIGHT("p5", " carefully, step by step, with every detail"), "stop", False), (RIGHT("p5"), "stop", False),
           (RIGHT("p5", "!"), "stop", True)],
    "p6": [(RIGHT("p6"), "length", False)],
    "p7": [(f"The answer is {ANSWER['p7']}.", "stop", False)],          # right by the fallback grading, but no \boxed{}
    "p8": [(RIGHT("p8"), "stop", False)],
}
LOOP_CONT = {"p3": [("So the sum is done.\n\nThe answer is \\boxed{13}.", "stop"), (LINE * 5, "loop")],
             "p4": [("We stop here: \\boxed{0}.", "stop"), ("Nothing.", "stop")]}
TEACHER = {"p3": [("<think>\nlet me see\n</think>\n\n" + RIGHT("p3", " as the teacher"), "stop")],
           "p6": [(RIGHT("p6", " as the teacher"), "stop")],
           "p9": [(RIGHT("p9", " the long way round, case by case"), "stop"), (RIGHT("p9", " in short"), "stop")],
           "p10": [(RIGHT("p10"), "length")]}


def graded(row: dict, solution: str, finish: str, sample: int, enum: bool = False) -> dict:
    out = {k: v for k, v in row.items() if k != "prefix"}
    pred = extract_prediction(solution)
    out.update(sample=sample, solution=solution.strip(), pred=pred, correct=bool(is_correct(pred, row["answer"])),
               new_tokens=len(solution.split()), finish=finish)
    if enum:
        out["enum_at"] = 1024
    return out


def fake_gen(cfg, name, rows, *, model, config, n, temperature, top_p, max_new_tokens):
    fake_gen.calls.append((name, model, len(rows), n, temperature))
    out = []
    for r in rows:
        pid = r["id"]
        if name == "greedy":
            out.append(graded(r, *GREEDY[pid], 0))
        elif name == "sample":
            given = SAMPLES.get(pid, [])
            for k in range(n):
                sol, fin, enum = given[k] if k < len(given) else (WRONG(pid), "stop", False)
                out.append(graded(r, sol, fin, k, enum))
        elif name == "loops":
            sol, fin = LOOP_CONT[pid][r["sample"]]
            o = graded(r, r["prefix"] + sol, fin, r["sample"])
            o["cont_tokens"] = len(sol.split())
            out.append(o)
        else:
            given = TEACHER.get(pid, [])
            for k in range(n):
                sol, fin = given[k] if k < len(given) else (WRONG(pid), "stop")
                out.append(graded(r, sol, fin, k))
    return out


def test_every_stage_with_a_fake_generator():
    tok = tokenizer()
    fake_gen.calls = []
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "pool.jsonl"), "w") as f:
            f.writelines(json.dumps({"id": p, "problem": f"Problem {p}?", "answer": a, "source": "s"}) + "\n"
                         for p, a in ANSWER.items())
        cfg = FixConfig(out_dir=os.path.join(d, "out"), problems=os.path.join(d, "pool.jsonl"), start=0, end=12, heldout=0,
                        loop_tries=2, min_room=16, val_rows=1, probe_rows=10, student="student", teacher="teacher")
        for stage in STAGES:
            run_stage(cfg, stage, gen=fake_gen, tok=tok)
        run_stage(cfg, "greedy", gen=fake_gen, tok=tok)                                  # done: skipped
        assert [c[0] for c in fake_gen.calls] == ["greedy", "sample", "loops", "teacher"]
        assert fake_gen.calls[1][1:] == ("student", 9, 4, 1.0), "every greedy answer not right is sampled 4 times"
        assert fake_gen.calls[2][2] == 4 and fake_gen.calls[3][1:3] == ("teacher", 6)

        rep = json.load(open(os.path.join(cfg.out_dir, "report.json")))
        b = rep["buckets"]
        assert (b["replay_pool"], b["self"], b["teacher"], b["unsolved"], b["loop"]) == (3, 3, 3, 3, 1), b
        loops = read_rows(os.path.join(cfg.out_dir, "loops.jsonl.gz"))
        assert {r["id"] for r in loops} == {"p3", "p4"} and all(r["fix_prefix"] == HEAD + LINE for r in loops)

        def rows(name):
            return read_rows(os.path.join(cfg.out_dir, name))

        both = {(r["source"], r["id"]): r for r in rows("sft_all.jsonl") + rows("val_all.jsonl")}
        assert set(both) == {("replay", "p0"), ("replay", "p1"), ("replay", "p2"), ("self", "p4"), ("self", "p5"),
                             ("self", "p8"), ("teacher", "p3"), ("teacher", "p6"), ("teacher", "p9"), ("loop", "p3")}
        assert both[("self", "p5")]["solution"] == RIGHT("p5"), "the shortest right sample that does not enumerate"
        assert both[("teacher", "p3")]["solution"] == RIGHT("p3", " as the teacher"), "the thinking is left out"
        assert both[("teacher", "p9")]["solution"] == RIGHT("p9", " in short")
        loop = both[("loop", "p3")]
        assert loop["prefix"] == HEAD + LINE and loop["solution"] == "So the sum is done.\n\nThe answer is \\boxed{13}."
        assert both[("replay", "p0")]["solution"] == RIGHT("p0")

        val = rows("val_all.jsonl")
        val_ids = {r["id"] for r in val}
        assert 1 <= len({r["source"] for r in val}) and all(r["id"] not in val_ids for r in rows("sft_all.jsonl"))
        self_rows = rows("sft_self.jsonl") + rows("val_self.jsonl")
        assert {r["source"] for r in self_rows} == {"replay", "self", "loop"}
        assert {(r["source"], r["id"]) for r in self_rows} == {k for k in both if k[0] != "teacher"}
        train_ids = {r["id"] for r in rows("sft_all.jsonl")}
        for name, ids in (("probe_a", {"p0", "p1", "p2"}), ("probe_b", {"p4", "p5", "p8"}), ("probe_c", {"p3", "p6", "p9"})):
            got = {r["id"] for r in rows(f"{name}.jsonl")}
            assert got == ids & train_ids, (name, got)
            assert all(set(r) <= {"id", "problem", "answer", "source", "rel_tol"} for r in rows(f"{name}.jsonl"))
        md = open(os.path.join(cfg.out_dir, "report.md")).read()
        assert "| self: a sample of its own is right | 3 |" in md and "| unsolved | 3 |" in md
        prog = [json.loads(line)["stage"] for line in open(os.path.join(cfg.out_dir, "progress.jsonl"))]
        assert prog == list(STAGES)
        print(f"fake fix set: {b}")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok {name}")
