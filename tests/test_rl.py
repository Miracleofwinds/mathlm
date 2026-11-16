"""GRPO with a step judge (train/rl.py, train/rl_judge.py) on the CPU: steps are cut as described, a step's first character
maps back to the sampled token that holds it, rewards and advantages follow the rules, the loss's gradient is that of
sum A_t w_t CE_t / norm, the judge reads one probability per step at the right places, and two steps of the whole loop run
with a fake vLLM and a fake judge.

    python -m tests.test_rl

Seconds. Needs the student tokenizer (tokenizer/qwen38-math96k) and math-verify; the judge test also needs the Qwen3.5-4B
tokenizer in the HF cache and skips with a message without it.
"""
import gzip
import json
import os
import re
import tempfile

import torch

from mathlm.model35 import CausalLM35, Model35Config
from mathlm.train.rl import RLConfig, Sample, Scored, degraded, policy_loss, rewards_and_advantages, train
from mathlm.train.rl_judge import StepJudge, TokenBytes, encode_judge, split_steps, token_at
from tests.test_score_teacher import TEACHER, TOKENIZER, tiny_teacher


def tiny(vocab: int = 101_760) -> CausalLM35:
    torch.manual_seed(0)
    cfg = Model35Config(vocab_size=vocab, hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=2,
                        num_key_value_heads=1, head_dim=16, linear_num_key_heads=2, linear_num_value_heads=2,
                        linear_key_head_dim=8, linear_value_head_dim=8, max_position_embeddings=4096, precision="fp32")
    return CausalLM35(cfg)


def test_split_steps():
    text = ("Let x be the number we want.\n\n**Step 1: Set up.**\n\nWe have 2x + 3 = 7 from the problem.\n\nOk.\n\n"
            "Therefore the answer is \\boxed{2}.")
    parts = [text[s:e] for s, e in split_steps(text)]
    assert parts == ["Let x be the number we want.", "**Step 1: Set up.**\n\nWe have 2x + 3 = 7 from the problem.\n\nOk.",
                     "Therefore the answer is \\boxed{2}."], parts
    many = "\n\n".join(f"Paragraph number {i} says something." for i in range(30))
    spans = split_steps(many, max_steps=24)
    assert len(spans) == 15 and spans[0][0] == 0 and spans[-1][1] == len(many)
    assert all(a[1] < b[0] for a, b in zip(spans, spans[1:]))


def test_token_at_finds_the_token_holding_a_character():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    tb = TokenBytes(tok)
    text = "Let $x=3$ — so 你好 works.\n\nNext step: $x^2 = 9$.\n\n**Answer.** \\boxed{9}"
    ids = tok(text, add_special_tokens=False).input_ids + [tok.convert_tokens_to_ids("<|im_end|>")]
    dec = tok.decode(ids, skip_special_tokens=True)
    assert dec == text
    starts = tb.starts(ids)
    for s, _ in split_steps(dec, min_chars=1):
        k = token_at(starts, dec, s)
        before = len(tok.decode(ids[:k], skip_special_tokens=True))
        upto = len(tok.decode(ids[:k + 1], skip_special_tokens=True))
        assert before <= s < upto, (s, k, before, upto)


def test_rewards_and_advantages():
    cfg = RLConfig(flag_penalty=0.5, error_penalty=0.1, reward_invalid=-0.2)
    g1 = [dict(n_tokens=4, invalid=False, right=True), dict(n_tokens=4, invalid=False, right=True, first_tok=1),
          dict(n_tokens=4, invalid=False, right=False, first_tok=2), dict(n_tokens=4, invalid=True, right=False)]
    g2 = [dict(n_tokens=3, invalid=False, right=False, first_tok=1), dict(n_tokens=3, invalid=False, right=False)]
    rewards_and_advantages([g1, g2], cfg)
    assert [r["reward"] for r in g1] == [1.0, 0.5, 0.0, -0.2]
    m = 1.3 / 4
    close = lambda a, b: all(abs(x - y) < 1e-9 for x, y in zip(a, b)) and len(a) == len(b)
    assert close(g1[0]["adv"], [1 - m] * 4) and close(g1[1]["adv"], [0.5 - m] * 4)
    assert close(g1[2]["adv"], [0.0, 0.0, -m - 0.1, -m - 0.1]) and close(g1[3]["adv"], [-0.2 - m] * 4)
    assert close(g2[0]["adv"], [0.0, -0.1, -0.1]) and close(g2[1]["adv"], [0.0] * 3)
    # right answers keep 1 and only their doubted steps are pushed down; an invalid answer the judge read is split too
    cfg = RLConfig(right_flag_mode="steps", flag_step_penalty=0.1, error_penalty=0.1, reward_invalid=-0.2)
    g3 = [dict(n_tokens=5, invalid=False, right=True, first_tok=1, doubted=[(1, 3)]),
          dict(n_tokens=4, invalid=False, right=False, first_tok=2),
          dict(n_tokens=4, invalid=True, right=False, first_tok=1), dict(n_tokens=3, invalid=True, right=False)]
    rewards_and_advantages([g3], cfg)
    assert [r["reward"] for r in g3] == [1.0, 0.0, -0.2, -0.2]
    m = 0.6 / 4
    assert close(g3[0]["adv"], [1 - m, -0.1, -0.1, 1 - m, 1 - m]) and close(g3[1]["adv"], [0.0, 0.0, -m - 0.1, -m - 0.1])
    assert close(g3[2]["adv"], [0.0] + [-0.2 - m - 0.1] * 3) and close(g3[3]["adv"], [-0.2 - m] * 3)


def test_degraded():
    cfg = RLConfig(stop_acc_drop=0.03, stop_loop_factor=2.0)
    first = {"eval/dev_acc": 0.30, "eval/dev_loop": 0.004}
    assert degraded({"eval/dev_acc": 0.28, "eval/dev_loop": 0.019}, first, cfg) == ""     # looping limit: 2 x 1%, not 2 x 0.4%
    assert "accuracy" in degraded({"eval/dev_acc": 0.26, "eval/dev_loop": 0.0}, first, cfg)
    assert "looping" in degraded({"eval/dev_acc": 0.30, "eval/dev_loop": 0.021}, first, cfg)
    assert degraded({"eval/dev_acc": 0.0, "eval/dev_loop": 1.0}, None, cfg) == ""
    assert degraded({"eval/dev_acc": 0.0, "eval/dev_loop": 1.0}, first, RLConfig()) == ""


def test_policy_loss_gradient_matches_reference():
    model = tiny(vocab=64)
    batch = [Scored([1, 2, 3], [4, 5, 6, 7], [-1.0, -2.0, -9.0, -3.0], [0.5, -0.2, 0.1, 0.3], 0),
             Scored([8, 9], [10, 11], [-0.1, float("nan")], [-1.0, 0.7], 1)]
    cfg = RLConfig(tis_cap=2.0, loss_chunk=3)
    loss, lp, w = policy_loss(model, batch, model.lm_head.weight, 10.0, cfg, "cpu", torch.float32, 0)
    loss.backward()
    got = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    ref, lps = 0.0, []
    for s in batch:
        logp = torch.log_softmax(model.forward_logits(torch.tensor([s.prompt + s.ids])).float(), -1)[0]
        P = len(s.prompt)
        t = logp[torch.arange(P - 1, P - 1 + len(s.ids)), torch.tensor(s.ids)]
        v = torch.tensor(s.vlp)
        wr = torch.exp(t.detach() - v).clamp(max=2.0)
        wr = torch.where(torch.isnan(wr), torch.ones_like(wr), wr)
        ref = ref + (torch.tensor(s.adv) * wr * -t).sum() / 10.0
        lps.append(t.detach())
    ref.backward()
    assert torch.allclose(lp, torch.cat(lps), atol=1e-5)
    assert torch.allclose(loss, ref, atol=1e-6), (float(loss), float(ref))
    for n, p in model.named_parameters():
        if p.grad is not None:
            assert torch.allclose(got[n], p.grad, rtol=1e-4, atol=1e-7), n
    assert float(w.max()) <= 2.0 and float(w[-1]) == 1.0


def test_judge_reads_one_probability_per_step():
    from transformers import AutoTokenizer

    try:
        tok = AutoTokenizer.from_pretrained(TEACHER, local_files_only=True)
    except Exception as e:  # not cached
        print(f"skipped: no {TEACHER} tokenizer in the HF cache ({type(e).__name__})")
        return
    j = StepJudge.__new__(StepJudge)
    j.tok, j.model, j.device, j.batch_tokens = tok, tiny_teacher(), "cpu", 4096
    j.correct, j.incorrect = tok.convert_tokens_to_ids("Ġcorrect"), tok.convert_tokens_to_ids("Ġincorrect")
    j.w2, j.pad = j.model.lm_head.weight.detach().float()[[j.correct, j.incorrect]], j.correct
    items = [("What is 2+3?", "5", ["We add 2 and 3 {braces}.", "So the answer is \\boxed{5}."]), ("Q2", "1", ["one step"])]
    p, n = j.score(items)
    assert [len(x) for x in p] == [2, 1] and all(0 < v < 1 for x in p for v in x) and n > 0
    e = encode_judge(tok, *items[0], j.correct)
    assert all(e.ids[i + 1] == j.correct for i in e.label_pos)
    assert tok.decode(e.ids).endswith("</think>\n\nStep 1: correct\nStep 2: correct\n")
    assert "Step 1: We add 2 and 3 {braces}." in tok.decode(e.ids)
    with torch.no_grad():
        h = j.model(torch.tensor([e.ids]))[0, e.label_pos].float()
        ref = torch.softmax(h @ j.w2.T, -1)[:, 0]
    assert torch.allclose(torch.tensor(p[0]), ref, atol=1e-5)


class FakeSampler:
    TEXTS = ["We compute 2 + 3 = 5 as asked.\n\nSo the answer is \\boxed{5}.",
             "We compute 2 + 3 = 6 as asked.\n\nSo the answer is \\boxed{6}.", "No idea at all.", "Loop loop loop loop"]

    def __init__(self, tok):
        self.tok, self.loads = tok, 0

    def make(self, text, finish="stop"):
        end = [self.tok.convert_tokens_to_ids("<|im_end|>")] if finish == "stop" else []
        ids = self.tok(text, add_special_tokens=False).input_ids + end
        return Sample(ids, [-1.0] * len(ids), finish, text)

    def sample(self, prompts, n, temperature, max_tokens, stop_ids):
        return [[self.make(self.TEXTS[k % 4], "length" if k % 4 == 3 else "stop") for k in range(n)] for _ in prompts]

    def greedy(self, prompts, max_tokens, stop_ids):
        return [self.make(self.TEXTS[0]) for _ in prompts]

    def load_weights(self, named):
        assert all(isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in named)
        self.loads += 1


class FakeJudge:
    def score(self, items):
        return [[0.9] * (len(s) - 1) + [0.9 if "boxed{5}" in s[-1] else 0.1] for _, _, s in items], 100


def test_two_steps_with_fakes():
    from transformers import AutoTokenizer

    with tempfile.TemporaryDirectory() as tmp:
        tiny().save_hf(os.path.join(tmp, "start"), TOKENIZER)
        rows = [{"id": f"p{i}", "problem": "What is 2 + 3?", "answer": "5"} for i in range(10)]
        for name in ("problems", "dev"):
            with open(os.path.join(tmp, f"{name}.jsonl"), "w") as f:
                f.writelines(json.dumps(r) + "\n" for r in rows)
        out = os.path.join(tmp, "out")
        cfg = RLConfig(out_dir=out, model=os.path.join(tmp, "start"), problems=os.path.join(tmp, "problems.jsonl"),
                       dev=os.path.join(tmp, "dev.jsonl"), dev_rows=4, steps=2, prompts_per_step=2, samples_per_prompt=4,
                       micro_batch_tokens=256, lr=1e-3, warmup_steps=0, eval_interval=1, save_interval=0, sample_interval=1,
                       grade_workers=0, check_sync=False, device="cpu", precision="fp32")
        sampler = FakeSampler(AutoTokenizer.from_pretrained(TOKENIZER))
        train(cfg, sampler=sampler, judge=FakeJudge())
        with open(os.path.join(out, "log.jsonl")) as f:
            log = [json.loads(line) for line in f]
        steps = [r for r in log if "reward" in r]
        evals = [r for r in log if "eval/dev_acc" in r]
        assert [r["step"] for r in steps] == [1, 2] and [r["step"] for r in evals] == [0, 1, 2]
        for r in steps:
            assert abs(r["reward"] - 0.15) < 1e-9 and r["acc"] == 0.25 and r["invalid"] == 0.5 and r["signal"] == 1.0
            assert r["trained_seqs"] == 8 and r["right_flagged"] == 0.0 and r["wrong_located"] == 1.0
            assert r["grad_norm"] > 0 and abs(r["lp_diff"]) >= 0
        assert all(r["eval/dev_acc"] == 1.0 for r in evals) and sampler.loads == 2
        with gzip.open(os.path.join(out, "samples", "step_0001.jsonl.gz"), "rt") as f:
            dumped = [json.loads(line) for line in f]
        wrong = [d for d in dumped if d["pred"] == "6"]
        assert len(dumped) == 8 and wrong and all(d["first_step"] == 1 and d["first_tok"] > 0 for d in wrong)
        assert os.path.exists(os.path.join(out, "hf", "model.safetensors"))
        print(f"two fake steps: reward {steps[0]['reward']:.2f}, grad norms {[round(r['grad_norm'], 4) for r in steps]}, "
              f"nll {steps[0]['nll']:.2f} -> {steps[1]['nll']:.2f}")


class DoubtingJudge:
    """Doubts the first step of every answer."""

    def score(self, items):
        return [[0.1] + [0.9] * (len(s) - 1) for _, _, s in items], 100


def test_resumed_run_judging_everything_stops_at_its_time_limit():
    import random

    from transformers import AutoTokenizer

    with tempfile.TemporaryDirectory() as tmp:
        tiny().save_hf(os.path.join(tmp, "start"), TOKENIZER)
        rows = [{"id": f"p{i}", "problem": "What is 2 + 3?", "answer": "5"} for i in range(10)]
        for name in ("problems", "dev"):
            with open(os.path.join(tmp, f"{name}.jsonl"), "w") as f:
                f.writelines(json.dumps(r) + "\n" for r in rows)
        out = os.path.join(tmp, "out")
        cfg = RLConfig(out_dir=out, model=os.path.join(tmp, "start"), problems=os.path.join(tmp, "problems.jsonl"),
                       dev=os.path.join(tmp, "dev.jsonl"), dev_rows=4, steps=10, start_step=3, max_hours=1e-9,
                       prompts_per_step=2, samples_per_prompt=4, micro_batch_tokens=256, lr=1e-3, warmup_steps=0,
                       judge_invalid=True, right_flag_mode="steps", eval_interval=25, save_interval=25, sample_interval=25,
                       grade_workers=0, check_sync=False, device="cpu", precision="fp32")
        sampler = FakeSampler(AutoTokenizer.from_pretrained(TOKENIZER))
        train(cfg, sampler=sampler, judge=DoubtingJudge())
        with open(os.path.join(out, "log.jsonl")) as f:
            log = [json.loads(line) for line in f]
        steps = [r for r in log if "reward" in r]
        assert [r["step"] for r in steps] == [4] and [r["step"] for r in log if "eval/dev_acc" in r] == [3, 4]
        s = steps[0]
        assert abs(s["reward"] - 0.15) < 1e-9 and s["right_flagged"] == 1.0 and s["invalid_located"] == 1.0
        assert 0 < s["tok_up"] < 1 and 0 < s["tok_down"] < 1 and abs(s["tok_up"] + s["tok_down"] - 1) < 1e-9
        for k in (3, 4):
            with open(os.path.join(out, "eval", f"step_{k:04d}.jsonl")) as f:
                res = [json.loads(line) for line in f]
            assert len(res) == 4 and all(r["right"] and r["pred"] == "5" for r in res)
        with open(os.path.join(out, "hf_step")) as f:
            assert f.read().strip() == "4"
        assert os.path.exists(os.path.join(out, "hf", "model.safetensors")) and not os.path.exists(os.path.join(out, "hf.new"))
        with gzip.open(os.path.join(out, "samples", "step_0004.jsonl.gz"), "rt") as f:
            dumped = [json.loads(line) for line in f]
        order = list(range(10))
        random.Random(cfg.seed).shuffle(order)
        assert {d["id"] for d in dumped} == {f"p{order[6]}", f"p{order[7]}"}      # the problems of steps 1-3 were skipped
        right = [d for d in dumped if d["right"] and not d["invalid"]]
        assert right and all(d["reward"] == 1.0 and d["doubted"] and d["adv_first"] == [-0.1] for d in right)
        assert all(abs(d["adv_last"][0] - 0.85) < 1e-9 for d in right)
        assert all(d["first_step"] == 0 for d in dumped if d["invalid"])
        print(f"resumed fake step: reward {s['reward']:.2f}, tokens up {s['tok_up']:.2f}, down {s['tok_down']:.2f}")


# --------------------------------------------------------------------------- B1: extra rollouts for the all-wrong groups
WRONG = "Let us add the two numbers.\n\nWe compute 2 + 3 = 6 as asked.\n\nSo the answer is \\boxed{6}."
RIGHT = "Let us add the two numbers.\n\nSo the answer is \\boxed{5}."
W1 = "We compute 2 + 3 carefully [fixed]."
W2 = "So the sum is worked out again [fixed2]."


def case_of(text: str) -> int:
    return int(re.search(r"case (\d+)", text).group(1))


class StepJudgeStub:
    """Doubts each step that holds one of the marks; keeps what it read."""

    def __init__(self, marks=("= 6", "boxed{6}", "BAD")):
        self.marks, self.seen = marks, []

    def score(self, items):
        self.seen += items
        return [[0.1 if any(m in s for m in self.marks) else 0.9 for s in steps] for _, _, steps in items], 10


class CaseSampler(FakeSampler):
    """Answers by what its prompt holds: the problem alone -> WRONG; after "[fixed2]" -> right; after "[fixed]" -> right
    for even cases, wrong again (a step of its own doubted) for odd ones. Greedy answers are right."""

    def __init__(self, tok):
        super().__init__(tok)
        self.calls = []

    def sample(self, prompts, n, temperature, max_tokens, stop_ids):
        self.calls.append((prompts, n, max_tokens))
        out = []
        for p in prompts:
            s = self.tok.decode(p)
            if "[fixed2]" in s:
                t = "So the answer is \\boxed{5}."
            elif "[fixed]" in s:
                t = ("Then 2 + 3 = 5 indeed, as we see.\n\nSo the answer is \\boxed{5}." if case_of(s) % 2 == 0 else
                     "Then we look at it again carefully.\n\nWe get 2 + 3 = 6 again, sadly.\n\nSo the answer is \\boxed{6}.")
            else:
                t = WRONG
            out.append([self.make(t) for _ in range(n)])
        return out


class RoundSampler(CaseSampler):
    """Call 1 (the step's own samples): WRONG; call 2: right for even cases; call 3 on: right."""

    def sample(self, prompts, n, temperature, max_tokens, stop_ids):
        self.calls.append((prompts, n, max_tokens))
        k = len(self.calls)
        return [[self.make(RIGHT if k >= 3 or (k == 2 and case_of(self.tok.decode(p)) % 2 == 0) else WRONG) for _ in range(n)]
                for p in prompts]


class CaseGuide:
    """The 9B: a second-round message (its solution holds "[fixed]") gets W2; otherwise case 3 gets a rewrite that states
    the answer, case 4 a reply with no rewrite, the rest W1."""

    def __init__(self):
        self.users = []

    def rewrite(self, users):
        self.users += users
        out = []
        for u in users:
            if "[fixed]" in u:
                out.append((f"<corrected_step>\n[Step 4]\n{W2}\n</corrected_step>", "stop", 20))
            elif case_of(u) % 5 == 3:
                out.append(("<corrected_step>\nWe compute 2 + 3 = 5 [fixed], so the answer is \\boxed{5}.\n</corrected_step>",
                            "stop", 25))
            elif case_of(u) % 5 == 4:
                out.append(("I cannot rewrite this step.", "stop", 6))
            else:
                out.append((f"<corrected_step>\n{W1}\n</corrected_step>", "stop", 15))
        return out


def main_records(tok, tb, cfg, rows, prompts, sampler, judge):
    """The step's own samples, graded and judged as train() does."""
    from mathlm.train.rl import grade, judge_records

    recs = []
    for gi, (r, group) in enumerate(zip(rows, sampler.sample(prompts, cfg.samples_per_prompt, 1.0, cfg.max_new_tokens, []))):
        for s in group:
            text = tok.decode(s.ids, skip_special_tokens=True)
            pred, ok = grade((text, r["answer"], 0.0, True))
            recs.append({"group": gi, "id": r["id"], "problem": r["problem"], "answer": r["answer"], "text": text, "ids": s.ids,
                         "vlp": s.logprobs, "finish": s.finish, "n_tokens": len(s.ids), "loop": False, "pred": pred,
                         "right": ok, "invalid": s.finish == "length" or pred is None})
    judge_records(recs, judge, cfg, tb)
    groups = [[r for r in recs if r["group"] == gi] for gi in range(len(rows))]
    rewards_and_advantages(groups, cfg)
    return groups


def test_judge_records_reads_the_prefix_but_marks_only_sampled_tokens():
    from transformers import AutoTokenizer

    from mathlm.train.rl import judge_records

    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    tb, cfg, end = TokenBytes(tok), RLConfig(judge_invalid=True), tok.convert_tokens_to_ids("<|im_end|>")
    student, w = "Let us add the two numbers.\n\n", "We compute 2 + 3 = 6 BAD rewrite."

    def rec(text):
        ids = tok(text, add_special_tokens=False).input_ids + [end]
        return {"problem": "What is 2 + 3?", "answer": "5", "prefix": student + w + "\n\n",
                "rws": [(len(student), len(student) + len(w))], "text": tok.decode(ids, skip_special_tokens=True), "ids": ids,
                "n_tokens": len(ids), "invalid": False}

    a = rec("Then we check it once more.\n\nWe get 2 + 3 = 6 again.\n\nSo the answer is \\boxed{6}.")
    b = rec("Then we stop.\n\nSo the answer is \\boxed{5}.")     # its short first paragraph joins the doubted rewrite
    judge = StepJudgeStub()
    judge_records([a, b], judge, cfg, tb)
    assert judge.seen[0][2][:3] == ["Let us add the two numbers.", w, "Then we check it once more."]
    assert a["first_step"] == 3 and a["rw_doubted"] == [True] and len(a["doubted"]) == 2
    k = a["first_tok"]
    before, upto = (len(tok.decode(a["ids"][:i], skip_special_tokens=True)) for i in (k, k + 1))
    assert before <= a["text"].index("We get") < upto and a["doubted"][0][0] == k and a["doubted"][1][1] == a["n_tokens"]
    assert b["first_step"] is None and b["first_tok"] is None and b["doubted"] == [] and b["rw_doubted"] == [True]
    assert b["spans"][1][0] < len(b["prefix"]) < b["spans"][1][1]


def test_guided_rollouts_go_on_from_the_rewrite():
    from transformers import AutoTokenizer

    from mathlm.chat import format_prompt
    from mathlm.train.rl import extra_rollouts

    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    tb = TokenBytes(tok)
    cfg = RLConfig(extra_mode="guide", samples_per_prompt=4, extra_samples=4, extra_rounds=2, sft_weight=0.5,
                   judge_invalid=True, right_flag_mode="steps")
    rows = [{"id": f"p{i}", "problem": f"What is 2 + 3? (case {i})", "answer": "5"} for i in range(5)]
    prompts = [tok(format_prompt(r["problem"])).input_ids for r in rows]
    sampler, judge, guide = CaseSampler(tok), StepJudgeStub(), CaseGuide()
    groups = main_records(tok, tb, cfg, rows, prompts, sampler, judge)
    sets, sft, st, tim, replies = extra_rollouts(cfg, 0, groups, rows, prompts, sampler, judge, guide, None, tok, tb, [])
    assert (st["x_eligible"], st["g_req1"], st["g_ok1"], st["g_leak1"], st["g_fail1"]) == (5, 5, 3, 1, 1)
    assert (st["x_sets1"], st["x_rescued1"], st["g_req2"], st["g_ok2"], st["x_sets2"], st["x_rescued2"]) == (3, 2, 1, 1, 1, 1)
    # the 9B saw the student's steps and the judge's step; the student goes on from the steps before it and the rewrite
    assert "Step 2 is the first step with an error" in guide.users[0] and "[Step 1]\nLet us add the two numbers." in guide.users[0]
    base, enc = "Let us add the two numbers.\n\n", lambda x: tok(x, add_special_tokens=False).input_ids
    s0 = next(s for s in sets if s["group"] == 0)
    assert s0["prefix"] == base + W1 + "\n\n" and s0["rws"] == [(len(base), len(base) + len(W1))]
    assert s0["prompt"] == prompts[0] + enc(base) + enc(W1 + "\n\n") and s0["room"] == cfg.max_new_tokens - len(enc(base) + enc(W1 + "\n\n"))
    assert all(r["right"] and r["reward"] == 1.0 and r["adv"] == [0.0] * r["n_tokens"] for r in s0["recs"])
    assert sampler.calls[1][2] == [s["room"] for s in sets if s["round"] == 1]
    # case 1 goes wrong again: pushed down from its own doubted step, then a second round from there
    r1 = next(s for s in sets if s["group"] == 1 and s["round"] == 1)["recs"][0]
    assert not r1["right"] and r1["first_tok"] > 0 and r1["adv"][0] == 0.0 and r1["adv"][-1] == -0.1
    s1 = next(s for s in sets if s["group"] == 1 and s["round"] == 2)
    assert "Step 4 is the first step with an error" in guide.users[-1]
    assert s1["prefix"] == base + W1 + "\n\nThen we look at it again carefully.\n\n" + W2 + "\n\n" and len(s1["rws"]) == 2
    assert all(r["right"] for r in s1["recs"]) and s1["rws"][0] == s0["rws"][0]
    # each rewrite on a path to a right answer once, at sft_weight, with no importance weight
    assert sorted(s.group for s in sft) == [0, 1, 1, 2]
    assert all(s.kind == "sft" and s.vlp == [] and s.adv == [0.5] * len(s.ids) for s in sft)
    assert any(s.group == 0 and s.prompt == prompts[0] + enc(base) and s.ids == enc(W1 + "\n\n") for s in sft)
    assert any(s.group == 1 and s.ids == enc(W2 + "\n\n") for s in sft)
    assert [x["round"] for x in replies] == [1] * 5 + [2] and sum(x["leak"] for x in replies) == 1
    assert sum(not x["ok"] and not x["leak"] for x in replies) == 1 and st["g_tokens"] == (15 * 3 + 25 + 6 + 20) / 6


def test_fresh_rollouts_answer_again_with_their_own_baseline():
    from transformers import AutoTokenizer

    from mathlm.chat import format_prompt
    from mathlm.train.rl import extra_rollouts

    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    tb = TokenBytes(tok)
    cfg = RLConfig(extra_mode="fresh", samples_per_prompt=4, extra_samples=2, extra_rounds=2, judge_invalid=True,
                   right_flag_mode="steps")
    rows = [{"id": f"p{i}", "problem": f"What is 2 + 3? (case {i})", "answer": "5"} for i in range(5)]
    prompts = [tok(format_prompt(r["problem"])).input_ids for r in rows]
    sampler = RoundSampler(tok)
    groups = main_records(tok, tb, cfg, rows, prompts, sampler, StepJudgeStub())
    sets, sft, st, tim, replies = extra_rollouts(cfg, 0, groups, rows, prompts, sampler, StepJudgeStub(), None, None, tok, tb, [])
    assert (st["x_eligible"], st["x_sets1"], st["x_rescued1"], st["x_sets2"], st["x_rescued2"]) == (5, 5, 3, 2, 2)
    assert sft == [] and replies == [] and not any(k.startswith("g_") for k in st)
    assert all(s["prompt"] == prompts[s["group"]] and s["prefix"] == "" and len(s["recs"]) == 2 for s in sets)
    assert sorted(s["group"] for s in sets if s["round"] == 2) == [1, 3] and sampler.calls[1][2] == [cfg.max_new_tokens] * 5
    wrong = next(s for s in sets if s["group"] == 1 and s["round"] == 1)["recs"]
    assert all(r["reward"] == 0.0 and r["first_step"] == 1 and r["adv"][-1] == -0.1 for r in wrong)


def test_stop_rules():
    from mathlm.train.rl import lp_stop, nll_stop

    cfg = RLConfig(stop_nll_frac=0.6)
    assert nll_stop([0.5] * 10 + [0.31] * 10, cfg) == "" and nll_stop([0.5] * 10 + [0.29] * 9, cfg) == ""
    assert "below 0.6 times" in nll_stop([0.5] * 10 + [0.29] * 10, cfg)
    assert "fell to 0.390" in nll_stop([0.39] * 10, RLConfig(stop_min_nll=0.4)) and nll_stop([0.39] * 9, RLConfig(stop_min_nll=0.4)) == ""
    cfg = RLConfig(stop_lp_diff=0.1)
    assert lp_stop([0.01] * 4 + [0.4], cfg) == "" and lp_stop([0.2] * 4, cfg) == "" and "drifted" in lp_stop([0.2] * 5, cfg)
    assert degraded({"eval/dev_acc": 0.0, "eval/dev_loop": 0.5}, {"eval/dev_acc": 0.3, "eval/dev_loop": 0.0},
                    RLConfig(stop_acc_drop=0.03, stop_loop_factor=2.0)).startswith("dev looping")


class FadingSampler(FakeSampler):
    """Greedy answers right at the first evaluation only."""

    evals = 0

    def greedy(self, prompts, max_tokens, stop_ids):
        self.evals += 1
        return [self.make(self.TEXTS[0] if self.evals == 1 else self.TEXTS[1]) for _ in prompts]


def run_fakes(tmp, sampler, judge, guide=None, rows=None, **kw):
    tiny().save_hf(os.path.join(tmp, "start"), TOKENIZER)
    rows = rows or [{"id": f"p{i}", "problem": "What is 2 + 3?", "answer": "5"} for i in range(10)]
    for name in ("problems", "dev"):
        with open(os.path.join(tmp, f"{name}.jsonl"), "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
    out = os.path.join(tmp, "out")
    cfg = RLConfig(out_dir=out, model=os.path.join(tmp, "start"), problems=os.path.join(tmp, "problems.jsonl"),
                   dev=os.path.join(tmp, "dev.jsonl"), dev_rows=4, micro_batch_tokens=256, lr=1e-3, warmup_steps=0,
                   grade_workers=0, check_sync=False, device="cpu", precision="fp32", **kw)
    train(cfg, sampler=sampler, judge=judge, guide=guide)
    with open(os.path.join(out, "log.jsonl")) as f:
        return out, [json.loads(line) for line in f]


def test_low_accuracy_ends_the_run_after_stop_acc_evals_evaluations():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    for evals, ran in ((2, [1, 2]), (1, [1])):
        with tempfile.TemporaryDirectory() as tmp:
            out, log = run_fakes(tmp, FadingSampler(tok), FakeJudge(), steps=10, prompts_per_step=2, samples_per_prompt=4,
                                 eval_interval=1, save_interval=0, sample_interval=0, stop_acc_drop=0.03, stop_acc_evals=evals)
            assert [r["step"] for r in log if "reward" in r] == ran, (evals, log)
            assert not os.path.exists(os.path.join(out, "hf"))


def test_a_guided_step_with_fakes():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    rows = [{"id": f"p{i}", "problem": f"What is 2 + 3? (case {i})", "answer": "5"} for i in range(5)]
    with tempfile.TemporaryDirectory() as tmp:
        out, log = run_fakes(tmp, CaseSampler(tok), StepJudgeStub(), CaseGuide(), rows=rows, steps=1, prompts_per_step=5,
                             samples_per_prompt=4, skip_problems=0, extra_mode="guide", extra_samples=4, judge_invalid=True,
                             right_flag_mode="steps", eval_interval=0, save_interval=0, sample_interval=1)
        s = next(r for r in log if "reward" in r)
        assert s["acc"] == 0.0 and s["all_wrong"] == 1.0 and s["trained_seqs"] == 20
        assert (s["x_eligible"], s["g_ok1"], s["g_leak1"], s["x_rescued1"], s["x_rescued2"], s["sft_n"]) == (5, 3, 1, 2, 1, 4)
        assert s["x_rescued"] == 0.6 and s["x_rollouts"] == 16 and s["x_trained"] > 0 and s["sft_tokens"] > 0
        assert s["sft_nll"] > 0 and s["x_nll"] > 0 and "t_guide" in s and "t_xsample" in s
        with gzip.open(os.path.join(out, "samples", "step_0001_extra.jsonl.gz"), "rt") as f:
            dumped = [json.loads(line) for line in f]
        assert sum(d["kind"] == "guide" for d in dumped) == 16 and sum(d["kind"] == "reply" for d in dumped) == 6
        assert all("prefix" in d and "adv_first" in d for d in dumped if d["kind"] == "guide")
        print(f"guided fake step: {s['x_rescued']:.0%} of the all-wrong groups rescued, {s['sft_n']} rewrites trained, "
              f"sft nll {s['sft_nll']:.2f}")


def test_guide_client_talks_to_an_openai_server():
    import http.server
    import threading

    from mathlm.train import rl

    got = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            self.send_response(200 if self.path == "/health" else 404)
            self.end_headers()

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            got.append(body)
            if "FAIL" in body["prompt"]:
                self.send_response(500)
                self.end_headers()
                return
            data = json.dumps({"choices": [{"text": "<corrected_step>\nfixed\n</corrected_step>", "finish_reason": "stop"}],
                               "usage": {"completion_tokens": 7}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    sleep = rl.time.sleep
    rl.time.sleep = lambda s: None          # no waiting between the retries of the failing message
    try:
        cfg = RLConfig(guide_url=f"http://127.0.0.1:{srv.server_address[1]}", guide_tokenizer=TOKENIZER, guide_max_tokens=100,
                       guide_max_len=4096)
        out = rl.GuideClient(cfg, wait_s=5).rewrite(["Rewrite step 2.", "FAIL please", "x " * 5000])
    finally:
        rl.time.sleep = sleep
        srv.shutdown()
    assert out[0] == ("<corrected_step>\nfixed\n</corrected_step>", "stop", 7)
    assert out[1][1].startswith("error: HTTPError") and out[2] == ("", "too long", 0)
    first = next(b for b in got if "Rewrite step 2." in b["prompt"])
    assert first["model"] == "guide" and first["max_tokens"] == 100 and first["top_k"] == 20 and first["temperature"] == 0.7
    assert "<|im_start|>user\nRewrite step 2.<|im_end|>" in first["prompt"] and first["prompt"].rstrip().endswith("</think>")
    assert sum("FAIL" in b["prompt"] for b in got) == 3


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok {name}")
