"""B0, the guidance pilot (README, "RL"): can the RL student use Qwen3.5-9B's guidance on the problems it gets all wrong, and
in which form? Nothing is trained; the numbers decide how B1 gives the all-wrong groups of GRPO a positive signal.

    python -m mathlm.train.guide_pilot configs/guide_b0.yaml --stage sample      # then judge, guide, retry, nll, judge2,
                                                                                  # guide2, retry2, report: a process each
    python -m mathlm.train.guide_pilot configs/guide_b0.yaml --stage all         # every stage in this process

Each stage writes its file in out_dir and is skipped when the file is there, so a pipeline started again goes on where it
stopped; progress.jsonl gets a line per stage (counts and seconds).
  sample   the student (vLLM, bf16, as the RL run sampled it) answers the last n_problems problems of the RL run's order
           (order_seed; the run used the first 4,000) first_samples times at temperature 1, up to max_new_tokens. A group with
           no right answer gives one of its finished wrong answers that have at least two steps, at random; n_pick of those
           groups, at random, are the picks -> samples.jsonl.gz, picks.jsonl
  judge    the RL run's step judge (rl_judge.py, bf16) reads each picked answer; its first doubted step -> judged.jsonl
  guide    the 9B (vLLM, fp8) with thinking finds the first wrong step itself and writes what is wrong, a hint and the step
           rewritten (GUIDE_TASK); without thinking it rewrites the step the judge doubted (FAST_TASK). Each part is checked
           for the reference answer (leaks) -> guides.jsonl.gz
  retry    the student answers again, retries times in each condition below -> retries.jsonl.gz
  nll      the student's NLL per token of its own wrong step, of each rewrite after the same prefix, and of its own steps
           before them (the student in this repo's model35) -> nll.jsonl
  judge2   the judge reads every wrong answer of condition C, prefix included: where its first doubted step is -> judge2.jsonl.gz
  guide2   a pick whose C answers are all wrong gives one of them whose first doubted step comes after the prefix, at random,
           and the 9B rewrites that step without thinking (FAST_TASK) -> guide2.jsonl
  retry2   the student goes on from that second rewrite, retries times (condition C2) -> retries2.jsonl.gz
  report   per condition: accuracy, pass@4 (unbiased, from the retries samples), pass@8, cut and unanswered, answers that
           repeat the picked wrong answer; paired differences with bootstrap intervals, on all picks and on those whose
           guidance did not leak; the judge against the 9B; why C answers fail; the second round -> report.json, report.md

Conditions (an answer is graded whole, with its prefix, by its last \\boxed{} as the RL reward is; a prefix counts toward
max_new_tokens, as it would in B1):
  F    the problem again
  R    the problem, and the picked answer up to the step the 9B found, to go on from
  Rj   the same, up to the step the judge doubted
  C    R's prefix and the 9B's rewrite of that step (thinking), then a blank line
  Cf   Rj's prefix and the 9B's rewrite of that step (no thinking), then a blank line
  H1   the problem followed by "Hint: <the 9B's hint>"
  H1r  the same with the hint written for another pick
  H2   a second turn: the picked answer, then "Your answer is not correct. <what is wrong> <hint> Please try again, ..."
  H2w  a second turn that only says the answer is not correct
A leak is the reference answer in a part of the guidance (leak_candidates): what follows an "=", a \\boxed{}, and, unless the
answer is a whole number below 10, any math span or number.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import multiprocessing as mp
import os
import random
import re
import time
from dataclasses import dataclass

from ..chat import IM_END, IM_START, MATH_INSTRUCTION, end_token_ids, format_prompt
from ..data.loop_guard import looping
from ..data.problem_sets import is_correct, last_boxed, parse_number, read_jsonl
from .common import load_config
from .rl_judge import split_steps

STAGES = ("sample", "judge", "guide", "retry", "nll", "judge2", "guide2", "retry2", "report")
CONDITIONS = ("F", "R", "Rj", "C", "Cf", "H1", "H1r", "H2", "H2w")
PAIRS = (("C", "R"), ("Cf", "Rj"), ("R", "F"), ("C", "F"), ("C", "Cf"), ("H1", "H1r"), ("H1", "F"), ("H2", "H2w"),
         ("H2", "F"), ("C", "H1"))


@dataclass
class PilotConfig:
    out_dir: str = "out/guide_b0"
    student: str = "out/rl_prm2_545m/hf"    # the RL run's step-125 export
    precision: str = "auto"                 # the student in model35 for the nll stage: fla_fused on CUDA, fp32 elsewhere
    guide: str = "Qwen/Qwen3.5-9B"          # writes the guidance (vLLM)
    guide_config: str = "fp8_s16"           # gen_corpus.CONFIGS: fp8 weights and KV cache, the user's rule for generation
    judge: str = "Qwen/Qwen3.5-9B"          # the RL run's step judge (bf16)
    problems: str = "data/pool/stage2.jsonl"
    order_seed: int = 1                     # the RL run's problem order (configs/rl_prm2_545m.yaml)
    n_problems: int = 1200                  # from the end of that order
    first_samples: int = 8
    n_pick: int = 500
    retries: int = 8
    max_new_tokens: int = 2048
    max_prompt_tokens: int = 512
    student_max_len: int = 4096
    student_gpu_mem: float = 0.85
    student_max_seqs: int = 512
    guide_gpu_mem: float = 0.85
    guide_max_len: int = 16384
    think_tokens: int = 8192
    fast_tokens: int = 1024
    think_temperature: float = 0.6          # Qwen's recommended sampling, thinking
    think_top_p: float = 0.95
    fast_temperature: float = 0.7           # and without thinking
    fast_top_p: float = 0.8
    top_k: int = 20
    judge_threshold: float = 0.5
    judge_batch_tokens: int = 32_768
    max_steps: int = 24
    min_room: int = 32                      # a prefix leaving fewer new tokens than this drops the condition for that pick
    bootstrap: int = 2000
    grade_workers: int = 16
    seed: int = 0
    device: str = "auto"


# --------------------------------------------------------------------------- the 9B's prompts
HEAD = ("You are a math tutor. Below are a math problem, its correct final answer, and a student's solution split into "
        "numbered steps. The student's final answer is wrong.\n\n"
        "Problem:\n{problem}\n\n"
        "Correct final answer (for checking only; never reveal it):\n{answer}\n\n"
        "Student's solution:\n{solution}")
GUIDE_TASK = """Your tasks:
1. Find the first step that contains an error: a wrong calculation, a wrong formula or fact, a misreading of the problem, or a claim that does not follow from the steps before it.
2. In one or two sentences, say what is wrong in that step.
3. In one or two sentences, give a hint that would let the student fix that step by themselves, without doing the work for them.
4. Rewrite that step correctly, the way this student would write it: continue directly from the steps before it, keep the same notation and formatting and about the same length, and do only that step's work. Do not go on to finish the solution.

Never state the correct final answer anywhere in your reply.
If you find no error, or you believe the given correct answer is wrong, reply only with <first_wrong_step>0</first_wrong_step>.

Reply in exactly this format:
<first_wrong_step>N</first_wrong_step>
<mistake>...</mistake>
<hint>...</hint>
<corrected_step>
...
</corrected_step>"""
FAST_TASK = """Step {k} is the first step with an error. Rewrite step {k} correctly, the way this student would write it: continue directly from the steps before it, keep the same notation and formatting and about the same length, and do only that step's work. Do not go on to finish the solution, and never state the correct final answer.

Reply with the rewritten step only, in this format:
<corrected_step>
...
</corrected_step>"""
FEEDBACK = "Your answer is not correct. {extra}Please try again, and put your final answer within \\boxed{{}}."


def solution_block(steps: list[str]) -> str:
    return "\n\n".join(f"[Step {k}]\n{s.strip()}" for k, s in enumerate(steps, 1))


def guide_user(problem: str, answer: str, steps: list[str]) -> str:
    return HEAD.format(problem=problem.strip(), answer=answer, solution=solution_block(steps)) + "\n\n" + GUIDE_TASK


def fast_user(problem: str, answer: str, steps: list[str], k: int) -> str:
    return HEAD.format(problem=problem.strip(), answer=answer, solution=solution_block(steps)) + "\n\n" + FAST_TASK.format(k=k)


def _tag(body: str, name: str) -> str:
    m = re.search(rf"<{name}>\s*(.*?)\s*</{name}>", body, flags=re.S)
    return m.group(1).strip() if m else ""


def clean_step(text: str) -> str:
    """A rewritten step without a step label the 9B may have copied ("[Step 3]", "Step 3:")."""
    text = re.sub(r"^\s*\[Step \d+\]\s*\n?", "", text.strip())
    return re.sub(r"^Step \d+:\s*", "", text).strip()


def reply_body(text: str, think: bool) -> str | None:
    """The 9B's reply after its thinking; None when the thinking did not end."""
    if "</think>" in text:
        return text.rsplit("</think>", 1)[1]
    return None if think else text


def parse_guidance(text: str, n_steps: int, think: bool = True) -> dict:
    """{ok, step, mistake, hint, corrected, why}: step is the first wrong step (1-based), 0 when the 9B found no error."""
    body = reply_body(text, think)
    if body is None:
        return {"ok": False, "why": "thinking did not end"}
    m = re.search(r"<first_wrong_step>\s*(\d+)\s*</first_wrong_step>", body)
    if not m:
        return {"ok": False, "why": "no step"}
    k = int(m.group(1))
    if k == 0:
        return {"ok": False, "step": 0, "why": "no error found"}
    if k > n_steps:
        return {"ok": False, "step": k, "why": "step out of range"}
    parts = {"mistake": _tag(body, "mistake"), "hint": _tag(body, "hint"), "corrected": clean_step(_tag(body, "corrected_step"))}
    if not all(parts.values()):
        return {"ok": False, "step": k, "why": "a part is missing"}
    return {"ok": True, "step": k, **parts}


def parse_rewrite(text: str) -> dict:
    body = reply_body(text, False)
    step = clean_step(_tag(body, "corrected_step"))
    return {"ok": True, "corrected": step} if step else {"ok": False, "why": "no rewrite"}


# --------------------------------------------------------------------------- leaks
_MATH = re.compile(r"\$\$(.+?)\$\$|\$(.+?)\$|\\\((.+?)\\\)|\\\[(.+?)\\\]", flags=re.S)
_AFTER_EQ = re.compile(r"=\s*\$?\s*([^=\n$]+)")
_CUT = re.compile(r",\s|;|\.\s|\.$|\s(?:and|so|which|then|because|for|since|to)\s|\\quad|\\text\{\s*(?:and|so)")
_NUMBER = re.compile(r"(?<![\w.^_])[-+]?\d[\d,]*(?:\.\d+)?(?:\s*/\s*\d+)?")


def all_boxed(text: str) -> list[str]:
    out, rest = [], text
    while (b := last_boxed(rest)) is not None:
        out.append(b)
        rest = rest[:rest.rfind("\\boxed")]
    return out


def leak_candidates(text: str, gold: str) -> list[str]:
    """What in `text` could state the reference answer: what follows each "=" up to a clause break, every \\boxed{}, and,
    unless the answer is a whole number below 10 (which turns up anywhere), every math span and every number."""
    cands = all_boxed(text)
    for m in _AFTER_EQ.finditer(text):
        cands.append(_CUT.split(m.group(1))[0].strip().rstrip(".").strip())
    g = parse_number(gold)
    small = g is not None and not g[1] and float(g[0]).is_integer() and abs(g[0]) < 10
    if not small:
        cands += [next(x for x in m.groups() if x is not None).strip() for m in _MATH.finditer(text)]
        cands += [x.replace(" ", "") for x in _NUMBER.findall(text)]
    seen, out = set(), []
    for c in cands:
        if c and len(c) <= 200 and c not in seen:
            seen.add(c)
            out.append(c)
    return out


def leaks(item: tuple[str, str]) -> bool:
    """Whether `text` states `gold` (in a worker process: math_verify can be slow)."""
    text, gold = item
    g = parse_number(gold)
    for c in leak_candidates(text, gold):
        p = None if re.search(r"\d[A-Za-z]", c) else parse_number(c)       # "7k", "2x": a product, not a number and a unit
        if g is not None and p is not None and p[1] == g[1] and abs(p[0] - g[0]) <= 1e-9 * max(1.0, abs(g[0])):
            return True
        if is_correct(c, gold):
            return True
    return False


# --------------------------------------------------------------------------- the student's prompts
def chat(problem: str) -> str:
    return format_prompt(problem, MATH_INSTRUCTION)


def second_turn(problem: str, wrong: str, extra: str = "") -> str:
    """The picked answer as the first assistant turn, then the feedback as a second user turn (mathlm/chat.py's ChatML)."""
    return (chat(problem) + f"{wrong.strip()}{IM_END}\n{IM_START}user\n{FEEDBACK.format(extra=extra)}{IM_END}\n"
            f"{IM_START}assistant\n")


def conditions(pick: dict, guide: dict | None, judged: dict | None, other_hint: str | None) -> dict[str, tuple[str, str]]:
    """{condition: (the student's whole input, the prefix of its answer in it)} for one pick, with the conditions its
    guidance allows."""
    text, spans, problem = pick["text"], pick["spans"], pick["problem"]
    base = chat(problem)
    out = {"F": (base, ""), "H2w": (second_turn(problem, text), "")}
    t = (guide or {}).get("think") or {}
    if t.get("ok"):
        pre = text[:spans[t["step"] - 1][0]]
        fix = pre + t["corrected"] + "\n\n"
        out["R"], out["C"] = (base + pre, pre), (base + fix, fix)
        out["H1"] = (chat(f"{problem.strip()}\nHint: {t['hint']}"), "")
        if other_hint:
            out["H1r"] = (chat(f"{problem.strip()}\nHint: {other_hint}"), "")
        out["H2"] = (second_turn(problem, text, f"{t['mistake']} {t['hint']} "), "")
    js = (judged or {}).get("judge_step")
    if js:
        pre = text[:spans[js - 1][0]]
        out["Rj"] = (base + pre, pre)
        f = (guide or {}).get("fast") or {}
        if f.get("ok"):
            fix = pre + f["corrected"] + "\n\n"
            out["Cf"] = (base + fix, fix)
    return out


def derangement(n: int, rng: random.Random) -> list[int]:
    """other[i] != i for every i (n >= 2): each element points to the next one of a random cycle."""
    perm = list(range(n))
    rng.shuffle(perm)
    other = [0] * n
    for a, b in zip(perm, perm[1:] + perm[:1]):
        other[a] = b
    return other


# --------------------------------------------------------------------------- numbers
def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k from n samples with c right (Chen et al. 2021)."""
    if k > n:
        return float(c > 0)
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def bootstrap_diff(a: list[float], b: list[float], rng, n: int) -> dict:
    """Mean of a - b over paired items, with a 95% interval from resampling the items (rng: numpy's Generator)."""
    import numpy as np

    d = np.asarray([x - y for x, y in zip(a, b)], dtype=float)
    if d.size == 0:
        return {"n": 0}
    means = np.sort(d[rng.integers(0, d.size, size=(n, d.size))].mean(axis=1))
    return {"n": int(d.size), "diff": float(d.mean()), "lo": float(means[int(0.025 * n)]),
            "hi": float(means[min(n - 1, int(0.975 * n))])}


# --------------------------------------------------------------------------- files
def path(cfg: PilotConfig, name: str) -> str:
    return os.path.join(cfg.out_dir, name)


def write_rows(p: str, rows: list[dict]) -> None:
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    opener = gzip.open if p.endswith(".gz") else open
    with opener(p + ".part", "wt") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(p + ".part", p)


def read_rows(p: str) -> list[dict]:
    opener = gzip.open if p.endswith(".gz") else open
    with opener(p, "rt") as f:
        return [json.loads(line) for line in f if line.strip()]


def progress(cfg: PilotConfig, stage: str, t0: float, **counts) -> None:
    rec = {"stage": stage, "seconds": round(time.time() - t0, 1), **counts}
    with open(path(cfg, "progress.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)


# --------------------------------------------------------------------------- workers (spawned, not forked from vLLM)
def grade_item(item: tuple[str, str, float, str | None]) -> tuple[str | None, bool, bool]:
    """(prediction, right, same as the picked wrong answer) for (whole answer, gold, rel_tol, picked prediction)."""
    text, gold, rel_tol, wrong = item
    pred = last_boxed(text)
    right = pred is not None and bool(is_correct(pred, gold, rel_tol))
    same = pred is not None and wrong is not None and not right and (pred.strip() == wrong.strip() or bool(is_correct(pred, wrong)))
    return pred, right, same


def pool_map(pool, fn, items: list, timeout: float = 1800.0) -> list:
    if pool is None:
        return [fn(x) for x in items]
    return pool.map_async(fn, items, chunksize=8).get(timeout=timeout)


# --------------------------------------------------------------------------- engines
@dataclass
class Gen:
    ids: list[int]
    finish: str                 # "stop" or "length"


class StudentLLM:
    """The student in vLLM, bf16 as the RL run sampled it, at temperature 1 with no top-p."""

    def __init__(self, cfg: PilotConfig):
        from vllm import LLM

        self.llm = LLM(model=cfg.student, dtype="bfloat16", max_model_len=cfg.student_max_len,
                       gpu_memory_utilization=cfg.student_gpu_mem, max_num_seqs=cfg.student_max_seqs, seed=cfg.seed)

    def sample(self, prompts: list[list[int]], n: int, max_tokens: list[int], stop_ids: list[int]) -> list[list[Gen]]:
        from vllm import SamplingParams

        params = [SamplingParams(n=n, temperature=1.0, top_p=1.0, max_tokens=m, stop_token_ids=stop_ids) for m in max_tokens]
        outs = self.llm.generate([{"prompt_token_ids": p} for p in prompts], params, use_tqdm=False)
        return [[Gen(list(c.token_ids), c.finish_reason or "stop") for c in o.outputs] for o in outs]


class GuideLLM:
    """The 9B in vLLM (gen_corpus.CONFIGS[guide_config]), prompted through its own chat template."""

    def __init__(self, cfg: PilotConfig):
        from transformers import AutoTokenizer
        from vllm import LLM

        from ..data.gen_corpus import CONFIGS

        self.cfg = cfg
        self.tok = AutoTokenizer.from_pretrained(cfg.guide)
        self.llm = LLM(model=cfg.guide, dtype="bfloat16", max_model_len=cfg.guide_max_len,
                       gpu_memory_utilization=cfg.guide_gpu_mem, seed=cfg.seed,
                       limit_mm_per_prompt={"image": 0, "video": 0}, **CONFIGS[cfg.guide_config])

    def render(self, user: str, think: bool) -> str:
        msgs = [{"role": "user", "content": user}]
        try:
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=think)
        except TypeError:
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def chat(self, users: list[str], think: bool) -> list[tuple[str, str, int]]:
        """(reply text, finish reason, tokens) for each user message."""
        from vllm import SamplingParams

        c = self.cfg
        prompts = [self.render(u, think) for u in users]
        lens = [len(self.tok(p, add_special_tokens=False).input_ids) for p in prompts]
        want = c.think_tokens if think else c.fast_tokens
        params = [SamplingParams(n=1, temperature=c.think_temperature if think else c.fast_temperature,
                                 top_p=c.think_top_p if think else c.fast_top_p, top_k=c.top_k,
                                 max_tokens=max(1, min(want, c.guide_max_len - n))) for n in lens]
        outs = self.llm.generate(prompts, params, use_tqdm=False)
        return [(o.outputs[0].text, o.outputs[0].finish_reason or "stop", len(o.outputs[0].token_ids)) for o in outs]


def student_tok(cfg: PilotConfig):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(cfg.student)
    return tok, end_token_ids(tok)


def spawn_pool(cfg: PilotConfig):
    return mp.get_context("spawn").Pool(cfg.grade_workers) if cfg.grade_workers > 0 else None


def run_samples(cfg, student, tok, stop_ids, jobs: list[dict], pool) -> list[dict]:
    """jobs: {pid, cond, input, prefix, wrong, answer, rel_tol}; retries answers each, graded with their prefix."""
    ids = [tok(j["input"]).input_ids for j in jobs]
    room = []
    for j, p in zip(jobs, ids):
        used = len(tok(j["prefix"], add_special_tokens=False).input_ids) if j["prefix"] else 0
        room.append(min(cfg.max_new_tokens - used, cfg.student_max_len - len(p)))
    keep = [i for i, r in enumerate(room) if r >= cfg.min_room]
    outs = student.sample([ids[i] for i in keep], cfg.retries, [room[i] for i in keep], stop_ids) if keep else []
    rows, items = [], []
    for i, group in zip(keep, outs):
        j = jobs[i]
        for k, g in enumerate(group):
            text = tok.decode(g.ids, skip_special_tokens=True)
            rows.append({"pid": j["pid"], "cond": j["cond"], "k": k, "text": text, "n_tokens": len(g.ids), "finish": g.finish,
                         "loop": bool(looping(g.ids)), "room": room[i]})
            items.append((j["prefix"] + text, j["answer"], float(j.get("rel_tol", 0.0)), j.get("wrong")))
    for r, (pred, right, same) in zip(rows, pool_map(pool, grade_item, items)):
        r.update(pred=pred, right=right, same=same, invalid=r["finish"] == "length" or r["loop"] or pred is None)
    return rows


# --------------------------------------------------------------------------- stages
def stage_sample(cfg: PilotConfig, student=None, pool=None) -> None:
    t0 = time.time()
    tok, stop_ids = student_tok(cfg)
    rows = [r for r in read_jsonl(cfg.problems) if r.get("answer") not in (None, "")]      # as rl.py reads them
    order = list(range(len(rows)))
    random.Random(cfg.order_seed).shuffle(order)
    probs = []
    for pos in order[len(order) - cfg.n_problems:]:
        r = rows[pos]
        p = tok(chat(r["problem"])).input_ids
        if len(p) <= cfg.max_prompt_tokens:
            probs.append((r, p))
    student = student or StudentLLM(cfg)
    outs = student.sample([p for _, p in probs], cfg.first_samples, [cfg.max_new_tokens] * len(probs), stop_ids)
    recs, items = [], []
    for g, ((r, _), group) in enumerate(zip(probs, outs)):
        for k, s in enumerate(group):
            text = tok.decode(s.ids, skip_special_tokens=True)
            recs.append({"group": g, "k": k, "id": r.get("id"), "problem": r["problem"], "answer": r["answer"],
                         "rel_tol": float(r.get("rel_tol", 0.0)), "text": text, "n_tokens": len(s.ids), "finish": s.finish,
                         "loop": bool(looping(s.ids))})
            items.append((text, r["answer"], float(r.get("rel_tol", 0.0)), None))
    for rec, (pred, right, _) in zip(recs, pool_map(pool, grade_item, items)):
        rec.update(pred=pred, right=right, invalid=rec["finish"] == "length" or rec["loop"] or pred is None)
    write_rows(path(cfg, "samples.jsonl.gz"), recs)

    rng = random.Random(cfg.seed)
    groups: dict[int, list[dict]] = {}
    for rec in recs:
        groups.setdefault(rec["group"], []).append(rec)
    all_wrong, picks = [], []
    for g, rs in groups.items():
        if any(r["right"] and not r["invalid"] for r in rs):
            continue
        cands = [r for r in rs if not r["invalid"] and len(split_steps(r["text"], cfg.max_steps)) >= 2]
        all_wrong.append(g)
        if cands:
            picks.append(rng.choice(cands))
    rng.shuffle(picks)
    picks = sorted(picks[:cfg.n_pick], key=lambda r: r["group"])
    out = [{"pid": i, "group": r["group"], "id": r["id"], "problem": r["problem"], "answer": r["answer"],
            "rel_tol": r["rel_tol"], "text": r["text"], "pred": r["pred"], "n_tokens": r["n_tokens"],
            "spans": split_steps(r["text"], cfg.max_steps)} for i, r in enumerate(picks)]
    write_rows(path(cfg, "picks.jsonl"), out)
    n = len(recs)
    progress(cfg, "sample", t0, problems=len(probs), samples=n, acc=round(sum(r["right"] and not r["invalid"] for r in recs) / max(1, n), 4),
             invalid=round(sum(r["invalid"] for r in recs) / max(1, n), 4), all_wrong_groups=len(all_wrong), picks=len(out))


def stage_judge(cfg: PilotConfig, judge=None) -> None:
    t0 = time.time()
    picks = read_rows(path(cfg, "picks.jsonl"))
    if judge is None:
        from .common import pick_device
        from .rl_judge import StepJudge

        judge = StepJudge(cfg.judge, pick_device(cfg.device), cfg.judge_batch_tokens)
    scores, _ = judge.score([(p["problem"], p["answer"], [p["text"][s:e] for s, e in p["spans"]]) for p in picks])
    out = []
    for p, sc in zip(picks, scores):
        bad = [k for k, x in enumerate(sc) if x < cfg.judge_threshold]
        out.append({"pid": p["pid"], "p": [round(x, 4) for x in sc], "judge_step": bad[0] + 1 if bad else None})
    write_rows(path(cfg, "judged.jsonl"), out)
    progress(cfg, "judge", t0, picks=len(out), located=sum(r["judge_step"] is not None for r in out))


def stage_guide(cfg: PilotConfig, guide=None, pool=None) -> None:
    t0 = time.time()
    picks = read_rows(path(cfg, "picks.jsonl"))
    judged = {r["pid"]: r for r in read_rows(path(cfg, "judged.jsonl"))}
    guide = guide or GuideLLM(cfg)
    steps = [[p["text"][s:e] for s, e in p["spans"]] for p in picks]
    think = guide.chat([guide_user(p["problem"], p["answer"], st) for p, st in zip(picks, steps)], think=True)
    t1 = time.time()
    fast_for = [i for i, p in enumerate(picks) if judged[p["pid"]]["judge_step"]]
    fast = guide.chat([fast_user(picks[i]["problem"], picks[i]["answer"], steps[i], judged[picks[i]["pid"]]["judge_step"])
                       for i in fast_for], think=False) if fast_for else []
    fast_by = dict(zip(fast_for, fast))
    out, checks = [], []
    for i, (p, (text, finish, n)) in enumerate(zip(picks, think)):
        t = parse_guidance(text, len(p["spans"]), think=True)
        rec = {"pid": p["pid"], "think": {**t, "raw": text, "finish": finish, "tokens": n}}
        if i in fast_by:
            ftext, ffinish, fn = fast_by[i]
            rec["fast"] = {**parse_rewrite(ftext), "raw": ftext, "finish": ffinish, "tokens": fn,
                           "step": judged[p["pid"]]["judge_step"]}
        for side, part in (("think", "mistake"), ("think", "hint"), ("think", "corrected"), ("fast", "corrected")):
            if rec.get(side, {}).get("ok"):
                checks.append((len(out), side, part))
        out.append(rec)
    found = pool_map(pool, leaks, [(out[i][side][part], picks[i]["answer"]) for i, side, part in checks])
    for (i, side, part), leak in zip(checks, found):
        out[i][side][f"leak_{part}"] = bool(leak)
    write_rows(path(cfg, "guides.jsonl.gz"), out)
    ok = [r for r in out if r["think"].get("ok")]
    progress(cfg, "guide", t0, picks=len(out), think_ok=len(ok), think_no_error=sum(r["think"].get("step") == 0 for r in out),
             think_unfinished=sum(r["think"]["why"] == "thinking did not end" for r in out if not r["think"].get("ok")),
             think_tokens=round(sum(r["think"]["tokens"] for r in out) / max(1, len(out))), think_seconds=round(t1 - t0),
             fast=len(fast), fast_ok=sum(r.get("fast", {}).get("ok", False) for r in out),
             leak_corrected=sum(r["think"].get("leak_corrected", False) for r in ok),
             leak_hint=sum(r["think"].get("leak_hint", False) or r["think"].get("leak_mistake", False) for r in ok))


def build_jobs(cfg: PilotConfig) -> list[dict]:
    picks = read_rows(path(cfg, "picks.jsonl"))
    judged = {r["pid"]: r for r in read_rows(path(cfg, "judged.jsonl"))}
    guides = {r["pid"]: r for r in read_rows(path(cfg, "guides.jsonl.gz"))}
    with_hint = [p["pid"] for p in picks if guides[p["pid"]]["think"].get("ok")]
    other = {}
    if len(with_hint) >= 2:
        d = derangement(len(with_hint), random.Random(cfg.seed + 1))
        other = {pid: guides[with_hint[d[i]]]["think"]["hint"] for i, pid in enumerate(with_hint)}
    jobs = []
    for p in picks:
        conds = conditions(p, guides[p["pid"]], judged[p["pid"]], other.get(p["pid"]))
        for c in CONDITIONS:
            if c in conds:
                jobs.append({"pid": p["pid"], "cond": c, "input": conds[c][0], "prefix": conds[c][1], "wrong": p["pred"],
                             "answer": p["answer"], "rel_tol": p.get("rel_tol", 0.0)})
    return jobs


def stage_retry(cfg: PilotConfig, student=None, pool=None) -> None:
    t0 = time.time()
    tok, stop_ids = student_tok(cfg)
    jobs = build_jobs(cfg)
    student = student or StudentLLM(cfg)
    rows, counts = [], {}
    for c in CONDITIONS:
        part = [j for j in jobs if j["cond"] == c]
        t = time.time()
        got = run_samples(cfg, student, tok, stop_ids, part, pool)
        rows += got
        counts[c] = {"picks": len({r["pid"] for r in got}), "acc": round(sum(r["right"] for r in got) / max(1, len(got)), 4),
                     "seconds": round(time.time() - t)}
        print(f"  {c}: {counts[c]}", flush=True)
    write_rows(path(cfg, "retries.jsonl.gz"), rows)
    progress(cfg, "retry", t0, samples=len(rows), **{f"{c}_acc": v["acc"] for c, v in counts.items()},
             **{f"{c}_picks": v["picks"] for c, v in counts.items()})


def stage_nll(cfg: PilotConfig, model=None) -> None:
    """The student's NLL per token of a step after a prefix: its own wrong step, the 9B's rewrite, and its own steps before."""
    import torch
    import torch.nn.functional as F

    from .common import autocast_ctx, pick_device, pick_dtype

    t0 = time.time()
    tok, _ = student_tok(cfg)
    picks = read_rows(path(cfg, "picks.jsonl"))
    judged = {r["pid"]: r for r in read_rows(path(cfg, "judged.jsonl"))}
    guides = {r["pid"]: r for r in read_rows(path(cfg, "guides.jsonl.gz"))}
    device = pick_device(cfg.device)
    dtype = pick_dtype("auto", device)
    if model is None:
        from .sft import load_model

        model = load_model(cfg.student, cfg.precision, device).to(device)
    model.eval()
    W = model.lm_head.weight

    @torch.no_grad()
    def nll(context: str, piece: str) -> tuple[float | None, int, float | None]:
        """(NLL per token of `piece` after `context`, its tokens, NLL per token of the answer's part of `context`)."""
        a = tok(context).input_ids
        ids = tok(context + piece).input_ids
        start = len(tok(context.split(f"{IM_START}assistant\n")[0] + f"{IM_START}assistant\n").input_ids)
        if ids[:len(a)] != a or len(ids) == len(a):
            return None, 0, None
        x = torch.tensor([ids], device=device)
        with autocast_ctx(device, dtype):
            h = model(x)[0]
        pos = torch.arange(max(start, 1) - 1, len(ids) - 1, device=device)
        logits = F.linear(h[pos].float(), W.float())
        lp = torch.log_softmax(logits, -1).gather(1, torch.tensor(ids[max(start, 1):], device=device)[:, None])[:, 0]
        cut = len(a) - max(start, 1)
        own = float(-lp[:cut].mean()) if cut > 0 else None
        return float(-lp[cut:].mean()), len(ids) - len(a), own

    out = []
    for p in picks:
        g, js = guides[p["pid"]], judged[p["pid"]]["judge_step"]
        rec = {"pid": p["pid"]}
        base = chat(p["problem"])
        for side, k, fix in (("think", (g["think"] or {}).get("step") if g["think"].get("ok") else None,
                              g["think"].get("corrected")),
                             ("fast", js if (g.get("fast") or {}).get("ok") else None, (g.get("fast") or {}).get("corrected"))):
            if not k:
                continue
            s, e = p["spans"][k - 1]
            pre = p["text"][:s]
            own_nll, own_n, before = nll(base + pre, p["text"][s:e])
            fix_nll, fix_n, _ = nll(base + pre, fix)
            rec[side] = {"step": k, "own": own_nll, "own_tokens": own_n, "fix": fix_nll, "fix_tokens": fix_n, "before": before}
        out.append(rec)
    write_rows(path(cfg, "nll.jsonl"), out)
    have = [r["think"] for r in out if "think" in r and r["think"]["own"] is not None and r["think"]["fix"] is not None]
    mean = lambda xs: round(sum(xs) / max(1, len(xs)), 3)
    progress(cfg, "nll", t0, picks=len(have), own=mean([h["own"] for h in have]), fix=mean([h["fix"] for h in have]),
             before=mean([h["before"] for h in have if h["before"] is not None]))


def c_prefixes(cfg: PilotConfig) -> dict[int, str]:
    jobs = build_jobs(cfg)
    return {j["pid"]: j["prefix"] for j in jobs if j["cond"] == "C"}


def stage_judge2(cfg: PilotConfig, judge=None) -> None:
    t0 = time.time()
    picks = {p["pid"]: p for p in read_rows(path(cfg, "picks.jsonl"))}
    guides = {r["pid"]: r for r in read_rows(path(cfg, "guides.jsonl.gz"))}
    prefix = c_prefixes(cfg)
    rows = [r for r in read_rows(path(cfg, "retries.jsonl.gz")) if r["cond"] == "C" and not r["right"] and not r["invalid"]]
    items, meta = [], []
    for r in rows:
        p, pre = picks[r["pid"]], prefix[r["pid"]]
        full = pre + r["text"]
        spans = split_steps(full, cfg.max_steps)
        fix_at = len(pre) - len(guides[r["pid"]]["think"]["corrected"]) - 2      # where the rewrite starts in the answer
        items.append((p["problem"], p["answer"], [full[s:e] for s, e in spans]))
        meta.append((r, spans, len(pre), fix_at))
    if judge is None and items:
        from .common import pick_device
        from .rl_judge import StepJudge

        judge = StepJudge(cfg.judge, pick_device(cfg.device), cfg.judge_batch_tokens)
    scores = judge.score(items)[0] if items else []
    out = []
    for (r, spans, n_pre, fix_at), sc in zip(meta, scores):
        bad = [k for k, x in enumerate(sc) if x < cfg.judge_threshold]
        loc = "none"
        if bad:
            s, e = spans[bad[0]]
            loc = "continuation" if s >= n_pre else ("rewrite" if e > fix_at else "student prefix")
        out.append({"pid": r["pid"], "k": r["k"], "first_step": bad[0] + 1 if bad else None, "loc": loc, "n_steps": len(spans),
                    "p": [round(x, 4) for x in sc]})
    write_rows(path(cfg, "judge2.jsonl.gz"), out)
    progress(cfg, "judge2", t0, answers=len(out), **{loc: sum(o["loc"] == loc for o in out)
                                                      for loc in ("continuation", "rewrite", "student prefix", "none")})


def stage_guide2(cfg: PilotConfig, guide=None, pool=None) -> None:
    t0 = time.time()
    picks = {p["pid"]: p for p in read_rows(path(cfg, "picks.jsonl"))}
    prefix = c_prefixes(cfg)
    retries = [r for r in read_rows(path(cfg, "retries.jsonl.gz")) if r["cond"] == "C"]
    by_pid: dict[int, list[dict]] = {}
    for r in retries:
        by_pid.setdefault(r["pid"], []).append(r)
    failed = [pid for pid, rs in sorted(by_pid.items()) if not any(r["right"] for r in rs)]
    judged = {}
    for j in read_rows(path(cfg, "judge2.jsonl.gz")):
        if j["loc"] == "continuation":
            judged.setdefault(j["pid"], []).append(j)
    rng = random.Random(cfg.seed + 2)
    todo = []
    for pid in failed:
        if pid in judged:
            j = rng.choice(judged[pid])
            r = next(x for x in by_pid[pid] if x["k"] == j["k"])
            full = prefix[pid] + r["text"]
            todo.append((pid, j, full, split_steps(full, cfg.max_steps)))
    guide = guide or (GuideLLM(cfg) if todo else None)
    replies = guide.chat([fast_user(picks[pid]["problem"], picks[pid]["answer"], [full[s:e] for s, e in spans], j["first_step"])
                          for pid, j, full, spans in todo], think=False) if todo else []
    out = []
    for (pid, j, full, spans), (text, finish, n) in zip(todo, replies):
        s, _ = spans[j["first_step"] - 1]
        rec = {"pid": pid, "k": j["k"], "step": j["first_step"], "n_steps": len(spans), "prefix": full[:s], **parse_rewrite(text),
               "raw": text, "finish": finish, "tokens": n}
        out.append(rec)
    found = pool_map(pool, leaks, [(o["corrected"], picks[o["pid"]]["answer"]) for o in out if o["ok"]])
    for o, leak in zip([o for o in out if o["ok"]], found):
        o["leak_corrected"] = bool(leak)
    write_rows(path(cfg, "guide2.jsonl"), out)
    progress(cfg, "guide2", t0, all_c_wrong=len(failed), with_error_after_prefix=len(todo), ok=sum(o["ok"] for o in out))


def stage_retry2(cfg: PilotConfig, student=None, pool=None) -> None:
    t0 = time.time()
    picks = {p["pid"]: p for p in read_rows(path(cfg, "picks.jsonl"))}
    jobs = []
    for g in read_rows(path(cfg, "guide2.jsonl")):
        if g["ok"]:
            p = picks[g["pid"]]
            pre = g["prefix"] + g["corrected"] + "\n\n"
            jobs.append({"pid": g["pid"], "cond": "C2", "input": chat(p["problem"]) + pre, "prefix": pre, "wrong": p["pred"],
                         "answer": p["answer"], "rel_tol": p.get("rel_tol", 0.0)})
    rows = []
    if jobs:
        tok, stop_ids = student_tok(cfg)
        student = student or StudentLLM(cfg)
        rows = run_samples(cfg, student, tok, stop_ids, jobs, pool)
    write_rows(path(cfg, "retries2.jsonl.gz"), rows)
    progress(cfg, "retry2", t0, picks=len({r["pid"] for r in rows}), acc=round(sum(r["right"] for r in rows) / max(1, len(rows)), 4))


# --------------------------------------------------------------------------- report
def per_pick(rows: list[dict]) -> dict[int, dict]:
    by: dict[int, list[dict]] = {}
    for r in rows:
        by.setdefault(r["pid"], []).append(r)
    out = {}
    for pid, rs in by.items():
        n, c = len(rs), sum(r["right"] for r in rs)
        out[pid] = {"n": n, "right": c, "acc": c / n, "pass4": pass_at_k(n, c, 4), "any": float(c > 0)}
    return out


def cond_summary(rows: list[dict], pids: set[int] | None = None) -> dict:
    rows = [r for r in rows if pids is None or r["pid"] in pids]
    if not rows:
        return {"picks": 0}
    pp = per_pick(rows)
    wrong = [r for r in rows if not r["right"] and not r["invalid"]]
    m = lambda xs: sum(xs) / max(1, len(xs))
    return {"picks": len(pp), "samples": len(rows), "acc": m([r["right"] for r in rows]),
            "pass4": m([v["pass4"] for v in pp.values()]), "pass_all": m([v["any"] for v in pp.values()]),
            "cut": m([r["finish"] == "length" for r in rows]), "unanswered": m([r["pred"] is None for r in rows]),
            "invalid": m([r["invalid"] for r in rows]), "tokens": m([r["n_tokens"] for r in rows]),
            "same_wrong_answer": m([r["same"] for r in wrong])}


def summarize(cfg: PilotConfig) -> dict:
    picks = {p["pid"]: p for p in read_rows(path(cfg, "picks.jsonl"))}
    judged = {r["pid"]: r for r in read_rows(path(cfg, "judged.jsonl"))}
    guides = {r["pid"]: r for r in read_rows(path(cfg, "guides.jsonl.gz"))}
    retries = read_rows(path(cfg, "retries.jsonl.gz"))
    by_cond = {c: [r for r in retries if r["cond"] == c] for c in CONDITIONS}
    import numpy as np

    rng = np.random.default_rng(cfg.seed + 3)
    think_ok = {pid for pid, g in guides.items() if g["think"].get("ok")}
    no_leak = {
        "C": {pid for pid in think_ok if not guides[pid]["think"].get("leak_corrected")},
        "Cf": {pid for pid, g in guides.items() if (g.get("fast") or {}).get("ok") and not g["fast"].get("leak_corrected")},
        "H": {pid for pid in think_ok if not guides[pid]["think"].get("leak_hint") and not guides[pid]["think"].get("leak_mistake")},
    }
    no_leak.update({"H1": no_leak["H"], "H1r": no_leak["H"], "H2": no_leak["H"], "H2w": no_leak["H"], "R": no_leak["C"],
                    "Rj": no_leak["Cf"], "F": set(picks)})
    not_last = {pid for pid in think_ok if guides[pid]["think"]["step"] < len(picks[pid]["spans"])}

    out: dict = {"picks": len(picks)}
    if os.path.exists(path(cfg, "progress.jsonl")):
        out["progress"] = read_rows(path(cfg, "progress.jsonl"))
    out["conditions"] = {c: cond_summary(rs) for c, rs in by_cond.items()}
    out["conditions_no_leak"] = {c: cond_summary(rs, no_leak[c]) for c, rs in by_cond.items()}
    out["C_not_last_step"] = cond_summary(by_cond["C"], not_last)
    pairs = {}
    for scope, keep in (("all", None), ("no_leak", no_leak)):
        for a, b in PAIRS:
            pa, pb = per_pick(by_cond[a]), per_pick(by_cond[b])
            common = sorted(set(pa) & set(pb) & (keep[a] & keep[b] if keep else set(pa)))
            pairs[f"{a}-{b}/{scope}"] = {
                "pass4": bootstrap_diff([pa[i]["pass4"] for i in common], [pb[i]["pass4"] for i in common], rng, cfg.bootstrap),
                "acc": bootstrap_diff([pa[i]["acc"] for i in common], [pb[i]["acc"] for i in common], rng, cfg.bootstrap)}
    out["pairs"] = pairs

    t = [g["think"] for g in guides.values()]
    both = [(judged[pid]["judge_step"], guides[pid]["think"]["step"]) for pid in think_ok if judged[pid]["judge_step"]]
    out["guidance"] = {
        "think_ok": len(think_ok), "no_error_found": sum(x.get("step") == 0 for x in t),
        "thinking_unfinished": sum(x.get("why") == "thinking did not end" for x in t),
        "other_failures": sum(not x.get("ok") and x.get("why") not in ("thinking did not end", "no error found") for x in t),
        "think_tokens_mean": sum(x["tokens"] for x in t) / max(1, len(t)),
        "rewrite_is_last_step": sum(guides[pid]["think"]["step"] == len(picks[pid]["spans"]) for pid in think_ok),
        "leak": {part: sum(guides[pid]["think"].get(f"leak_{part}", False) for pid in think_ok)
                 for part in ("mistake", "hint", "corrected")},
        "fast_ok": sum((g.get("fast") or {}).get("ok", False) for g in guides.values()),
        "fast_leak": sum((g.get("fast") or {}).get("leak_corrected", False) for g in guides.values()),
        "judge_located": sum(r["judge_step"] is not None for r in judged.values()),
        "judge_vs_9b": {"both": len(both), "same": sum(a == b for a, b in both), "within_1": sum(abs(a - b) <= 1 for a, b in both),
                        "judge_earlier": sum(a < b for a, b in both), "judge_later": sum(a > b for a, b in both)},
    }
    if os.path.exists(path(cfg, "nll.jsonl")):
        nl = read_rows(path(cfg, "nll.jsonl"))
        out["nll"] = {}
        for side in ("think", "fast"):
            have = [r[side] for r in nl if side in r and r[side]["own"] is not None and r[side]["fix"] is not None]
            m = lambda xs: sum(xs) / max(1, len(xs))
            out["nll"][side] = {"picks": len(have), "own_step": m([h["own"] for h in have]), "rewrite": m([h["fix"] for h in have]),
                                "own_tokens": m([h["own_tokens"] for h in have]), "rewrite_tokens": m([h["fix_tokens"] for h in have]),
                                "steps_before": m([h["before"] for h in have if h["before"] is not None])}

    c_rows = by_cond["C"]
    c_wrong = [r for r in c_rows if not r["right"]]
    fail = {"answers": len(c_wrong), "cut_or_unanswered": sum(r["invalid"] for r in c_wrong),
            "same_wrong_answer": sum(r["same"] for r in c_wrong if not r["invalid"]),
            "other_wrong_answer": sum(not r["same"] for r in c_wrong if not r["invalid"])}
    if os.path.exists(path(cfg, "judge2.jsonl.gz")):
        j2 = read_rows(path(cfg, "judge2.jsonl.gz"))
        fail["first_doubted"] = {loc: sum(j["loc"] == loc for j in j2) for loc in ("student prefix", "rewrite", "continuation", "none")}
    out["c_failures"] = fail
    if os.path.exists(path(cfg, "retries2.jsonl.gz")):
        r2 = read_rows(path(cfg, "retries2.jsonl.gz"))
        g2 = read_rows(path(cfg, "guide2.jsonl"))
        pc = per_pick(c_rows)
        failed = [pid for pid, v in pc.items() if v["right"] == 0]
        p2 = per_pick(r2)
        out["round2"] = {"c_picks": len(pc), "c_all_wrong": len(failed), "rewritten": sum(g["ok"] for g in g2),
                         "leak": sum(g.get("leak_corrected", False) for g in g2), **{k: v for k, v in cond_summary(r2).items()},
                         "rescued_round1": sum(v["right"] > 0 for v in pc.values()),
                         "rescued_round2": sum(p2[pid]["right"] > 0 for pid in failed if pid in p2)}
    return out


def render(s: dict) -> str:
    pct = lambda x: f"{100 * x:.1f}%"
    lines = [f"# B0 guidance pilot: {s['picks']} picks", ""]
    for p in s.get("progress", []):
        lines.append(f"- {p['stage']}: " + ", ".join(f"{k} {v}" for k, v in p.items() if k != "stage"))
    for title, key in (("All picks", "conditions"), ("Picks whose guidance did not leak", "conditions_no_leak")):
        lines += ["", f"## {title}", "", "| condition | picks | acc | pass@4 | pass@all | cut | no answer | tokens | repeats the wrong answer |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for c, v in s[key].items():
            if v.get("picks"):
                lines.append(f"| {c} | {v['picks']} | {pct(v['acc'])} | {pct(v['pass4'])} | {pct(v['pass_all'])} | {pct(v['cut'])} | "
                             f"{pct(v['unanswered'])} | {v['tokens']:.0f} | {pct(v['same_wrong_answer'])} |")
    v = s["C_not_last_step"]
    if v.get("picks"):
        lines += ["", f"C where the rewritten step is not the last: {v['picks']} picks, acc {pct(v['acc'])}, pass@4 {pct(v['pass4'])}"]
    lines += ["", "## Paired differences (95% bootstrap interval)", "", "| pair | picks | pass@4 | acc |", "|---|---|---|---|"]
    for name, d in s["pairs"].items():
        a, b = d["pass4"], d["acc"]
        if a.get("n"):
            lines.append(f"| {name} | {a['n']} | {100 * a['diff']:+.1f} [{100 * a['lo']:+.1f}, {100 * a['hi']:+.1f}] | "
                         f"{100 * b['diff']:+.1f} [{100 * b['lo']:+.1f}, {100 * b['hi']:+.1f}] |")
    lines += ["", "## Guidance", "", "```", json.dumps(s["guidance"], indent=1), "```"]
    for key in ("nll", "c_failures", "round2"):
        if key in s:
            lines += ["", f"## {key}", "", "```", json.dumps(s[key], indent=1), "```"]
    return "\n".join(lines) + "\n"


def stage_report(cfg: PilotConfig) -> None:
    t0 = time.time()
    s = summarize(cfg)
    with open(path(cfg, "report.json.part"), "w") as f:
        json.dump(s, f, indent=1)
    os.replace(path(cfg, "report.json.part"), path(cfg, "report.json"))
    with open(path(cfg, "report.md"), "w") as f:
        f.write(render(s))
    progress(cfg, "report", t0)
    print(render(s), flush=True)


OUTPUTS = {"sample": "picks.jsonl", "judge": "judged.jsonl", "guide": "guides.jsonl.gz", "retry": "retries.jsonl.gz",
           "nll": "nll.jsonl", "judge2": "judge2.jsonl.gz", "guide2": "guide2.jsonl", "retry2": "retries2.jsonl.gz",
           "report": "report.md"}


def run_stage(cfg: PilotConfig, stage: str, student=None, judge=None, guide=None, model=None, pool=None) -> None:
    if os.path.exists(path(cfg, OUTPUTS[stage])):
        print(f"{stage}: {OUTPUTS[stage]} is there already", flush=True)
        return
    os.makedirs(cfg.out_dir, exist_ok=True)
    own = pool is None and stage in ("sample", "guide", "retry", "guide2", "retry2")
    if own:
        pool = spawn_pool(cfg)
    try:
        if stage == "sample":
            stage_sample(cfg, student, pool)
        elif stage == "judge":
            stage_judge(cfg, judge)
        elif stage == "guide":
            stage_guide(cfg, guide, pool)
        elif stage == "retry":
            stage_retry(cfg, student, pool)
        elif stage == "nll":
            stage_nll(cfg, model)
        elif stage == "judge2":
            stage_judge2(cfg, judge)
        elif stage == "guide2":
            stage_guide2(cfg, guide, pool)
        elif stage == "retry2":
            stage_retry2(cfg, student, pool)
        else:
            stage_report(cfg)
    finally:
        if own and pool is not None:
            pool.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", nargs="?", default=None)
    ap.add_argument("--stage", required=True, choices=[*STAGES, "all"])
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()
    cfg = load_config(PilotConfig, args.config, args.set)
    for stage in STAGES if args.stage == "all" else [args.stage]:
        run_stage(cfg, stage)


if __name__ == "__main__":
    main()
