"""The guidance pilot (train/guide_pilot.py) on the CPU: the 9B's replies are parsed, leaks of the reference answer are found
and small whole numbers are not over-counted, each condition gives the student the input it should, pass@k and the
derangement are right, and every stage runs with a fake student, judge and 9B (and a tiny model35 for the NLL stage), with
the report counting what the fakes were made to do.

    python -m tests.test_guide_pilot

Seconds. Needs the student tokenizer (tokenizer/qwen38-math96k) and math-verify.
"""
import json
import os
import random
import re
import tempfile

from mathlm.chat import IM_END, IM_START
from mathlm.train.guide_pilot import (CONDITIONS, Gen, PilotConfig, chat, conditions, derangement, fast_user, guide_user,
                                      leaks, parse_guidance, parse_rewrite, pass_at_k, read_rows, run_stage, STAGES)
from mathlm.train.rl_judge import split_steps
from tests.test_rl import tiny
from tests.test_score_teacher import TOKENIZER

WRONG = "Let us add the numbers.\n\nWe compute 2 + 3 = 6 as asked.\n\nSo the answer is \\boxed{6}."


def test_parse_guidance():
    good = ("<think>\nStep 2 adds wrong.\n</think>\n\n<first_wrong_step>2</first_wrong_step>\n<mistake>2 + 3 is not 6."
            "</mistake>\n<hint>Add the two numbers again.</hint>\n<corrected_step>\n[Step 2]\nWe compute 2 + 3 carefully.\n"
            "</corrected_step>")
    g = parse_guidance(good, 3)
    assert g == {"ok": True, "step": 2, "mistake": "2 + 3 is not 6.", "hint": "Add the two numbers again.",
                 "corrected": "We compute 2 + 3 carefully."}, g
    assert parse_guidance("<think>\nstill thinking", 3) == {"ok": False, "why": "thinking did not end"}
    assert parse_guidance("</think><first_wrong_step>0</first_wrong_step>", 3)["why"] == "no error found"
    assert parse_guidance("</think><first_wrong_step>4</first_wrong_step>", 3)["why"] == "step out of range"
    assert parse_guidance(good.replace("<hint>Add the two numbers again.</hint>", ""), 3)["why"] == "a part is missing"
    assert parse_rewrite("<corrected_step>\nStep 3: We add again.\n</corrected_step>") == {"ok": True, "corrected": "We add again."}
    assert not parse_rewrite("We add again.")["ok"]
    user = guide_user("What is 2 + 3?", "5", ["Let us add.", "2 + 3 = 6."])
    assert "Correct final answer (for checking only; never reveal it):\n5\n" in user and "[Step 2]\n2 + 3 = 6." in user
    assert user.endswith("</corrected_step>") and "<first_wrong_step>N</first_wrong_step>" in user
    fast = fast_user("What is 2 + 3?", "5", ["Let us add.", "2 + 3 = 6."], 2)
    assert "Step 2 is the first step with an error. Rewrite step 2 correctly" in fast and "<first_wrong_step>" not in fast


def test_leaks():
    cases = [("So $3 \\times 4 = 12$ apples.", "12", True), ("Multiply 3 by 4 first.", "12", False),
             ("Square it: x^2, then divide by 2.", "2", False), ("so x = 2, and we go on.", "2", True),
             ("the probability is $\\frac{3}{4}$", "\\frac{3}{4}", True), ("There are 120 ways to order them.", "120", True),
             ("Then f(x) = x^2 + 1 for all x.", "x^2+1", True), ("We get \\boxed{7}.", "7", True),
             ("The total is 1,200 dollars", "1200", True), ("Use the 3 numbers, not 30.", "3.5", False),
             ("so y = 7k for some k", "7", False), ("the side is x = 7 m long", "7", True)]
    for text, gold, want in cases:
        assert leaks((text, gold)) == want, (text, gold, want)


def pick_for(text=WRONG, problem="What is 2 + 3?"):
    return {"pid": 0, "problem": problem, "answer": "5", "text": text, "pred": "6", "spans": split_steps(text)}


def test_conditions_give_the_student_the_right_input():
    p = pick_for()
    assert [p["text"][s:e] for s, e in p["spans"]] == WRONG.split("\n\n")
    g = {"think": {"ok": True, "step": 2, "mistake": "Wrong sum.", "hint": "Add carefully.", "corrected": "We compute 2 + 3 = 5."},
         "fast": {"ok": True, "corrected": "We add: 2 + 3 = 5."}}
    c = conditions(p, g, {"judge_step": 2}, "Count again.")
    assert set(c) == set(CONDITIONS)
    base = chat("What is 2 + 3?")
    assert base.endswith(f"{IM_START}assistant\n") and c["F"] == (base, "")
    assert c["R"] == (base + "Let us add the numbers.\n\n", "Let us add the numbers.\n\n") and c["Rj"] == c["R"]
    assert c["C"][1] == "Let us add the numbers.\n\nWe compute 2 + 3 = 5.\n\n" and c["C"][0] == base + c["C"][1]
    assert c["Cf"][1] == "Let us add the numbers.\n\nWe add: 2 + 3 = 5.\n\n"
    assert c["H1"] == (chat("What is 2 + 3?\nHint: Add carefully."), "") and "Hint: Count again." in c["H1r"][0]
    assert "What is 2 + 3?\nHint: Add carefully.\nPlease reason step by step" in c["H1"][0]
    turn = (f"{WRONG}{IM_END}\n{IM_START}user\nYour answer is not correct. Wrong sum. Add carefully. Please try again, and "
            f"put your final answer within \\boxed{{}}.{IM_END}\n{IM_START}assistant\n")
    assert c["H2"] == (base + turn, "")
    assert c["H2w"][0] == base + turn.replace("Wrong sum. Add carefully. ", "")
    bare = conditions(p, {"think": {"ok": False, "step": 0}}, {"judge_step": None}, None)
    assert set(bare) == {"F", "H2w"}
    first = conditions(p, {"think": {**g["think"], "step": 1}}, {"judge_step": 3}, None)
    assert first["R"] == (base, "") and first["Rj"][1] == WRONG[:WRONG.rindex("So the")] and "Cf" not in first


def test_pass_at_k_and_derangement():
    assert pass_at_k(8, 0, 4) == 0.0 and pass_at_k(8, 8, 4) == 1.0 and pass_at_k(8, 5, 4) == 1.0
    assert abs(pass_at_k(8, 1, 4) - 0.5) < 1e-12 and abs(pass_at_k(8, 2, 4) - (1 - 15 / 70)) < 1e-12
    rng = random.Random(0)
    for n in range(2, 12):
        d = derangement(n, rng)
        assert sorted(d) == list(range(n)) and all(d[i] != i for i in range(n))


# --------------------------------------------------------------------------- the pipeline with fakes
RIGHT_TAIL = "So the answer is \\boxed{5}."
WRONG_TAIL = "We then get 2 + 3 = 7.\n\nSo the answer is \\boxed{7}."


def index(text: str) -> int:
    return int(re.search(r"\(#(\d+)\)", text).group(1))


class FakeStudent:
    """First answers and F, R, Rj: WRONG. From a rewrite ([fixed]): right on even problems, a new error on odd ones; from a
    second rewrite ([fixed2]): right. The hint of its own problem: right on every other sample; a second turn with what is
    wrong: right on every fourth; otherwise WRONG again."""

    def __init__(self, tok):
        self.tok, self.calls = tok, 0

    def sample(self, prompts, n, max_tokens, stop_ids):
        self.calls += 1
        out = []
        for p, m in zip(prompts, max_tokens):
            assert m >= 32
            text = self.tok.decode(p)
            i = index(text)
            group = []
            for k in range(n):
                if "[fixed2]" in text:
                    t = RIGHT_TAIL
                elif "[fixed]" in text:
                    t = RIGHT_TAIL if i % 2 == 0 else WRONG_TAIL
                elif "Hint: Add again carefully" in text:
                    t = RIGHT_TAIL if index(text.split("Hint:")[1]) == i and k % 2 == 0 else WRONG
                elif "Your answer is not correct. The sum is wrong" in text:
                    t = RIGHT_TAIL if k % 4 == 0 else WRONG
                else:
                    t = WRONG
                ids = self.tok(t, add_special_tokens=False).input_ids + [stop_ids[0]]
                group.append(Gen(ids, "stop"))
            out.append(group)
        return out


class FakeJudge:
    BAD = ("= 6", "= 7", "boxed{6}", "boxed{7}")

    def score(self, items):
        return [[0.1 if any(b in s for b in self.BAD) else 0.9 for s in steps] for _, _, steps in items], 100


class FakeGuide:
    """With thinking: the first step holding "= 6"; problem `none_i`: no error found; problem `leak_i`'s rewrite states the
    answer. Without: a rewrite that states nothing, [fixed2] once the solution holds the first rewrite."""

    def __init__(self, leak_i: int, none_i: int):
        self.leak_i, self.none_i = leak_i, none_i

    def chat(self, users, think):
        out = []
        for u in users:
            i = index(u)
            if think:
                if i == self.none_i:
                    out.append(("<think>\nfine\n</think>\n\n<first_wrong_step>0</first_wrong_step>", "stop", 9))
                    continue
                k = next(int(m.group(1)) for m in re.finditer(r"\[Step (\d+)\]\n([^\[]*)", u) if "= 6" in m.group(2))
                fix = "We compute 2 + 3 = 5 [fixed]." if i == self.leak_i else "We compute 2 + 3 carefully [fixed]."
                out.append((f"<think>\nlook\n</think>\n\n<first_wrong_step>{k}</first_wrong_step>\n<mistake>The sum is wrong "
                            f"(#{i}).</mistake>\n<hint>Add again carefully (#{i}).</hint>\n<corrected_step>\n[Step {k}]\n{fix}\n"
                            f"</corrected_step>", "stop", 40))
            else:
                fix = "Now 2 + 3 gives five [fixed2]." if "[fixed]" in u else "We add 2 and 3 again [fixed]."
                out.append((f"<corrected_step>\n{fix}\n</corrected_step>", "stop", 12))
        return out


def test_every_stage_with_fakes():
    from transformers import AutoTokenizer

    with tempfile.TemporaryDirectory() as tmp:
        tiny().save_hf(os.path.join(tmp, "student"), TOKENIZER)
        rows = [{"id": f"p{i}", "problem": f"What is 2 + 3? (#{i})", "answer": "5", "source": "test"} for i in range(20)]
        with open(os.path.join(tmp, "problems.jsonl"), "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        cfg = PilotConfig(out_dir=os.path.join(tmp, "out"), student=os.path.join(tmp, "student"), problems=os.path.join(tmp, "problems.jsonl"),
                          order_seed=1, n_problems=12, n_pick=12, grade_workers=0, device="cpu", precision="fp32", bootstrap=200)
        order = list(range(20))
        random.Random(1).shuffle(order)
        leak_i, none_i = order[8], order[9]                         # both among the last 12, the picks
        student = FakeStudent(AutoTokenizer.from_pretrained(TOKENIZER))
        engines = {"student": student, "judge": FakeJudge(), "guide": FakeGuide(leak_i, none_i)}
        for stage in STAGES:
            run_stage(cfg, stage, **engines)
        calls = student.calls
        run_stage(cfg, "retry", **engines)                          # done already: skipped
        assert student.calls == calls

        picks = read_rows(os.path.join(cfg.out_dir, "picks.jsonl"))
        assert {p["id"] for p in picks} == {f"p{i}" for i in order[8:]} and all(p["text"] == WRONG for p in picks)
        s = json.load(open(os.path.join(cfg.out_dir, "report.json")))
        c = s["conditions"]
        assert {k: v["picks"] for k, v in c.items()} == {"F": 12, "R": 11, "Rj": 12, "C": 11, "Cf": 12, "H1": 11, "H1r": 11,
                                                          "H2": 11, "H2w": 12}
        guided = [index(p["problem"]) for p in picks if index(p["problem"]) != none_i]
        even = sum(i % 2 == 0 for i in guided)
        assert c["F"]["acc"] == c["R"]["acc"] == c["Rj"]["acc"] == c["H1r"]["acc"] == c["H2w"]["acc"] == 0.0
        assert abs(c["C"]["acc"] - even / 11) < 1e-9 and abs(c["C"]["pass4"] - even / 11) < 1e-9
        assert abs(c["Cf"]["acc"] - sum(index(p["problem"]) % 2 == 0 for p in picks) / 12) < 1e-9
        assert c["H1"]["acc"] == 0.5 and abs(c["H1"]["pass4"] - 69 / 70) < 1e-9 and c["H2"]["acc"] == 0.25    # 4 of 8 right
        assert c["H2w"]["same_wrong_answer"] == 1.0 and c["F"]["same_wrong_answer"] == 1.0
        clean = sum(i % 2 == 0 for i in guided if i != leak_i)
        assert s["conditions_no_leak"]["C"]["picks"] == 10 and abs(s["conditions_no_leak"]["C"]["acc"] - clean / 10) < 1e-9
        assert abs(s["pairs"]["C-R/all"]["pass4"]["diff"] - even / 11) < 1e-9 and s["pairs"]["C-R/all"]["pass4"]["n"] == 11
        g = s["guidance"]
        assert g["think_ok"] == 11 and g["no_error_found"] == 1 and g["leak"] == {"mistake": 0, "hint": 0, "corrected": 1}
        assert g["fast_ok"] == 12 and g["fast_leak"] == 0 and g["judge_located"] == 12
        assert g["judge_vs_9b"]["same"] == 11 and g["rewrite_is_last_step"] == 0
        odd = 11 - even
        f = s["c_failures"]
        assert f["answers"] == 8 * odd and f["other_wrong_answer"] == 8 * odd and f["first_doubted"]["continuation"] == 8 * odd
        r2 = s["round2"]
        assert r2["c_all_wrong"] == odd and r2["rewritten"] == odd and r2["acc"] == 1.0
        assert r2["rescued_round1"] == even and r2["rescued_round2"] == odd
        n = s["nll"]["think"]
        assert n["picks"] == 11 and n["own_step"] > 0 and n["rewrite"] > 0 and n["steps_before"] > 0
        assert [p["stage"] for p in s["progress"]] == list(STAGES[:-1])
        md = open(os.path.join(cfg.out_dir, "report.md")).read()
        assert "| C | 11 |" in md and "C-R/all" in md
        print(f"fake pilot: C acc {c['C']['acc']:.2f}, H1 {c['H1']['acc']:.2f}, H2 {c['H2']['acc']:.2f}, round 2 "
              f"{r2['acc']:.2f}; NLL own step {n['own_step']:.2f}, rewrite {n['rewrite']:.2f}")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok {name}")
