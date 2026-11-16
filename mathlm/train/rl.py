"""GRPO for the student with a step judge, on one GPU: vLLM samples in this process, the trainer updates this repo's model35 in
fp32 (fla_fused on CUDA), and after every update the new weights are loaded into vLLM in place.

    python -m mathlm.train.rl configs/rl_prm_545m.yaml
    python -m mathlm.train.rl configs/rl_prm_545m.yaml --set judge_mode=off --set out_dir=out/rl_vr_545m     # the control

A step takes prompts_per_step problems from `problems` (each once, in a shuffled order) and samples samples_per_prompt answers
to each at temperature 1, up to max_new_tokens. Rewards:
    1               the last \\boxed{} holds the reference answer (problem_sets.is_correct, in a pool of processes)
    0               it ends with a \\boxed{} answer that is wrong
    reward_invalid  cut at max_new_tokens, looping (loop_guard), or no \\boxed{} at all
The advantage is the reward minus its group's mean, not divided by the std (Dr. GRPO). With judge_mode=first_error, the step
judge (rl_judge.py, Qwen3.5-9B in the run) reads every answer that ends with a \\boxed{} (with judge_invalid, every answer),
and with p_k its probability that step k is correct, step k is doubted when p_k < judge_threshold. Then
    a right answer with a doubted step gets 1 - flag_penalty instead of 1 (before the group's mean is taken); with
    right_flag_mode=steps it keeps 1 and only the tokens of its doubted steps get min(A, 0) - flag_step_penalty;
    in a wrong answer (or an invalid one the judge read) the tokens before the first doubted step get an advantage of at
    least 0, so the steps that were fine are not pushed down, and the tokens from it on get error_penalty less. A group
    whose answers are all wrong, which plain GRPO cannot learn from, still pushes down where they go wrong, and no correct
    step earns anything, which would invite padding.
The loss is sum over sampled tokens of A_t * w_t * CE_t / (samples * norm_tokens), a constant normaliser as in Dr. GRPO,
with w_t = min(pi_train / pi_vllm, tis_cap) (truncated importance sampling: vLLM and the trainer run different kernels). One
update per batch, so the policy that sampled is the one updated and no ratio clipping is needed.

Before the first step the weight transfer is checked: vLLM's greedy answers must change when the trainer's weights are
loaded with every MLP down-projection halved, and come back when the real ones are loaded. Every eval_interval steps (and
before the first and after the last) the first dev_rows problems of `dev` are answered greedily and graded as run_eval
grades, each problem's result in eval/step_NNNN.jsonl. log.jsonl gets a row per step; samples/step_NNNN.jsonl.gz keeps every
answer of the steps that are multiples of sample_interval (and the last), with rewards and judge scores; out_dir/hf is the
bf16 export, written at save_interval and at the end, swapped in whole, with its step in out_dir/hf_step.

The run ends after `steps`, after the step that ends past max_hours from the start, or early when it goes bad: dev accuracy
more than stop_acc_drop below the first evaluation's (in stop_acc_evals evaluations in a row), dev looping above
stop_loop_factor times the first evaluation's (taken as at least 1%), the mean NLL of the last 10 steps below stop_min_nll or
below stop_nll_frac times that of the first 10, or vLLM's log-probabilities more than stop_lp_diff from the trainer's (mean
over the last 5 steps); out_dir/hf then keeps the export before. start_step resumes from an export (model=its hf): the
problems of that many steps are skipped (after the first skip_problems of the order), steps are numbered from there, and the
warmup starts again, as the optimizer does.

B1 (README, "RL"): with extra_mode, a group whose answers are all wrong gets extra rollouts, extra_samples at a time, in up to
extra_rounds rounds, each set with its own mean as the baseline (Dr. GRPO, the same rewards and judge rules):
    guide   the judge's first doubted step of one of its wrong answers (finished, two steps or more), at random, is rewritten
            by Qwen3.5-9B without thinking (guide_pilot.FAST_TASK; a vLLM server started next to this run, GuideClient), and
            the student goes on from the steps before it and the rewrite. A rewrite that states the reference answer, or is
            not there, is dropped. Next round, a set with no right answer gives one of its wrong continuations whose first
            doubted step lies in the continuation, and that step is rewritten in turn. Only the student's own tokens get
            advantages; a rewrite gets sft_weight on each of its tokens (no importance weight) once a continuation through it
            is right and the judge does not doubt the rewrite there.
    fresh   the student answers the problem again: the control for guide, with the same number of extra answers.
An answer after a prefix is graded on its own tokens, and the prefix counts toward max_new_tokens. The loss keeps its
normaliser (prompts_per_step * samples_per_prompt * norm_tokens), so the extra rollouts add to the update of the step's own
samples; log.jsonl's reward, acc, nll and the like stay those of the step's own samples, and the extra rollouts are logged
under x_*, g_* (the 9B) and sft_*. samples/step_NNNN_extra.jsonl.gz keeps them with the 9B's replies.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import multiprocessing as mp
import os
import random
import shutil
import time
import urllib.request
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ..chat import MATH_INSTRUCTION, end_token_ids, format_prompt
from ..data.loop_guard import looping
from ..data.problem_sets import extract_prediction, is_correct, last_boxed, read_jsonl
from .common import RunLogger, autocast_ctx, configure_optimizer, load_config, lr_at, pick_device, pick_dtype, set_seed
from .rl_judge import TokenBytes, split_steps, token_at


@dataclass
class RLConfig:
    out_dir: str = "out/rl_prm_545m"
    run_name: str = ""
    model: str = "out/midtrain3_545m/hf"
    precision: str = "auto"             # model35's kernel: auto is fla_fused on CUDA, fp32 elsewhere
    problems: str = "data/pool/stage2.jsonl"
    dev: str = "data/pool/dev.jsonl"
    dev_rows: int = 500
    steps: int = 100
    prompts_per_step: int = 32
    samples_per_prompt: int = 8
    temperature: float = 1.0            # only 1: vLLM's logprobs are of the raw distribution
    max_new_tokens: int = 2048
    max_prompt_tokens: int = 512
    lr: float = 1e-6
    warmup_steps: int = 5
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    micro_batch_tokens: int = 12_288
    norm_tokens: int = 1024
    loss_chunk: int = 1024
    tis_cap: float = 2.0
    reward_invalid: float = -0.2
    judge: str = "Qwen/Qwen3.5-9B"
    judge_mode: str = "first_error"     # or "off": plain GRPO on the rewards above
    judge_threshold: float = 0.5
    flag_penalty: float = 0.5
    error_penalty: float = 0.1
    judge_batch_tokens: int = 32_768
    max_steps_judged: int = 24
    judge_invalid: bool = False         # also judge cut, looping and unanswered answers, so their tokens before the first
                                        # doubted step are not pushed down
    right_flag_mode: str = "reward"     # "reward": a right answer with a doubted step gets 1 - flag_penalty; "steps": it keeps
                                        # 1 and only its doubted steps' tokens get min(A, 0) - flag_step_penalty
    flag_step_penalty: float = 0.1
    vllm_gpu_mem: float = 0.25
    vllm_max_seqs: int = 512
    vllm_eager: bool = True             # no CUDA graphs, as vLLM's RLHF example runs when it loads new weights in place
    eval_interval: int = 25
    save_interval: int = 50
    sample_interval: int = 25
    max_hours: float = 0.0              # end after the step that ends past this many hours from the start (0: no limit)
    stop_acc_drop: float = 0.0          # end when dev accuracy falls this far below the first evaluation's (0: never)
    stop_loop_factor: float = 0.0       # end when dev looping passes this times the first evaluation's, at least 1% (0: never)
    stop_min_nll: float = 0.0           # end when the mean NLL of the last 10 steps falls below this (0: never)
    stop_nll_frac: float = 0.0          # end when it falls below this times the mean NLL of the run's first 10 steps (0: never)
    stop_acc_evals: int = 1             # evaluations in a row below the stop_acc_drop line that end the run
    stop_lp_diff: float = 0.0           # end when vLLM's and the trainer's log-probabilities differ more than this, mean
                                        # |difference| over the last 5 steps (0: never)
    start_step: int = 0                 # resume from an export: skip the problems of this many steps, number steps from here
    skip_problems: int = 0              # problems of the order to skip before the first step (an earlier run used them)
    extra_mode: str = "off"             # "guide" or "fresh": extra rollouts for groups with no right answer (B1); "off"
    extra_samples: int = 4              # answers per extra set
    extra_rounds: int = 2
    extra_min_room: int = 64            # a prefix that leaves fewer new tokens than this is not gone on from
    sft_weight: float = 0.5             # per token of a rewrite that led to a right answer
    guide_url: str = "http://127.0.0.1:8100"        # the 9B's vLLM server (scripts/colab_rl_start.py starts it)
    guide_name: str = "guide"           # its --served-model-name
    guide_tokenizer: str = ""           # the 9B's tokenizer, for its chat template ("" = judge)
    guide_max_tokens: int = 768
    guide_max_len: int = 6144           # the server's --max-model-len
    guide_temperature: float = 0.7      # Qwen's recommended sampling without thinking, as in B0
    guide_top_p: float = 0.8
    guide_top_k: int = 20
    guide_timeout: float = 300.0
    guide_workers: int = 32             # requests in flight
    grade_workers: int = 16
    check_sync: bool = True
    seed: int = 0
    device: str = "auto"
    wandb: bool = False
    wandb_project: str = "mathlm"


@dataclass
class Sample:
    ids: list[int]              # sampled tokens, the end token included
    logprobs: list[float]       # vLLM's log-probability of each
    finish: str                 # "stop" or "length"
    text: str = ""


@dataclass
class Scored:
    prompt: list[int]
    ids: list[int]
    vlp: list[float]
    adv: list[float]            # one advantage per sampled token
    group: int
    rec: dict = field(default_factory=dict)
    kind: str = "main"          # "main": the step's own samples; "extra": B1's extra rollouts; "sft": a 9B rewrite


# --------------------------------------------------------------------------- grading (in worker processes)
def grade(item: tuple[str, str, float, bool]) -> tuple[str | None, bool]:
    """(prediction, right) for (text, gold, rel_tol, boxed_only). Rewards take only a \\boxed{} answer; evaluation grades
    as run_eval does (a boxed answer, else "answer is", else the last number)."""
    text, gold, rel_tol, boxed_only = item
    pred = last_boxed(text) if boxed_only else extract_prediction(text)
    return pred, pred is not None and bool(is_correct(pred, gold, rel_tol))


def grade_all(pool, items: list[tuple[str, str, float, bool]], timeout: float = 900.0) -> list[tuple[str | None, bool]]:
    return pool_map(pool, grade, items, timeout)


def pool_map(pool, fn, items: list, timeout: float = 900.0) -> list:
    if pool is None or not items:
        return [fn(x) for x in items]
    return pool.map_async(fn, items, chunksize=4).get(timeout=timeout)


# --------------------------------------------------------------------------- vLLM
class VLLMSampler:
    """vLLM's engine in this process (VLLM_ENABLE_V1_MULTIPROCESSING=0, set before vLLM is imported), so its model can take
    the trainer's weights in place through collective_rpc."""

    def __init__(self, path: str, max_model_len: int, gpu_mem: float, max_seqs: int, seed: int, eager: bool = True):
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")     # in case the function given to collective_rpc is sent
        from vllm import LLM

        self.llm = LLM(model=path, dtype="bfloat16", max_model_len=max_model_len, gpu_memory_utilization=gpu_mem,
                       max_num_seqs=max_seqs, seed=seed, enforce_eager=eager)
        self.max_model_len = max_model_len

    def _run(self, prompts, n, temperature, max_tokens, stop_ids) -> list[list[Sample]]:
        """max_tokens: one cap for all prompts, or one per prompt."""
        from vllm import SamplingParams

        caps = list(max_tokens) if isinstance(max_tokens, (list, tuple)) else [max_tokens] * len(prompts)
        params = [SamplingParams(n=n, temperature=temperature, top_p=1.0, max_tokens=max(1, min(m, self.max_model_len - len(p))),
                                 stop_token_ids=stop_ids, logprobs=0 if temperature > 0 else None) for p, m in zip(prompts, caps)]
        outs = self.llm.generate([{"prompt_token_ids": p} for p in prompts], params, use_tqdm=False)
        res = []
        for o in outs:
            group = []
            for c in o.outputs:
                ids = list(c.token_ids)
                lps = []
                if c.logprobs is not None:
                    for d, t in zip(c.logprobs, ids):
                        v = d[t]
                        lps.append(float(getattr(v, "logprob", v)))
                group.append(Sample(ids, lps, c.finish_reason or "stop", c.text))
            res.append(group)
        return res

    def sample(self, prompts, n, temperature, max_tokens, stop_ids) -> list[list[Sample]]:
        return self._run(prompts, n, temperature, max_tokens, stop_ids)

    def greedy(self, prompts, max_tokens, stop_ids) -> list[Sample]:
        return [g[0] for g in self._run(prompts, 1, 0.0, max_tokens, stop_ids)]

    def load_weights(self, named: list[tuple[str, torch.Tensor]]) -> None:
        def load(worker, weights):
            worker.get_model().load_weights(weights=weights)

        self.llm.collective_rpc(load, args=(named,))
        self.llm.reset_prefix_cache()


def vllm_weights(model) -> list[tuple[str, torch.Tensor]]:
    """The trainer's weights under the HF names vLLM loads from a checkpoint (a tied lm_head left out, as on disk), in bf16 as
    in the checkpoint."""
    return [(k, v.detach().to(torch.bfloat16)) for k, v in model.hf_state_dict().items()]


def check_sync(sampler, model, prompts: list[list[int]], stop_ids: list[int]) -> str:
    named = vllm_weights(model)
    a = [s.ids for s in sampler.greedy(prompts, 48, stop_ids)]
    sampler.load_weights([(k, v * 0.5 if k.endswith("mlp.down_proj.weight") else v) for k, v in named])
    b = [s.ids for s in sampler.greedy(prompts, 48, stop_ids)]
    sampler.load_weights(named)
    c = [s.ids for s in sampler.greedy(prompts, 48, stop_ids)]
    changed, back = sum(x != y for x, y in zip(a, b)), sum(x == z for x, z in zip(a, c))
    if changed == 0 or back < len(a) - 1:
        raise SystemExit(f"weight transfer to vLLM failed its check: {changed}/{len(a)} answers changed with halved MLP "
                         f"outputs, {back}/{len(a)} came back with the real weights")
    return f"weight transfer checked: {changed}/{len(a)} answers changed with halved MLP outputs, {back}/{len(a)} came back"


# --------------------------------------------------------------------------- the 9B (B1's guide), a vLLM server
class GuideClient:
    """Qwen3.5-9B behind vLLM's OpenAI-compatible server on this machine (fp8, scripts/colab_rl_start.py starts it before
    the run). Each user message goes through the 9B's chat template with thinking off, as guide_pilot.GuideLLM renders it,
    to /v1/completions, one request per message, guide_workers at a time (the server batches them)."""

    def __init__(self, cfg: RLConfig, wait_s: float = 300.0):
        from transformers import AutoTokenizer

        self.cfg = cfg
        self.tok = AutoTokenizer.from_pretrained(cfg.guide_tokenizer or cfg.judge)
        self.http = urllib.request.build_opener(urllib.request.ProxyHandler({}))     # the server is local: no proxy
        t0, last = time.time(), None
        while True:
            try:
                with self.http.open(cfg.guide_url + "/health", timeout=10) as r:
                    if r.status == 200:
                        break
            except Exception as e:  # not up yet
                last = e
            if time.time() - t0 > wait_s:
                raise SystemExit(f"the guide server at {cfg.guide_url} does not answer: {last!r}")
            time.sleep(5)

    def render(self, user: str) -> str:
        msgs = [{"role": "user", "content": user}]
        try:
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:       # a template without the switch
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def _one(self, prompt: str) -> tuple[str, str, int]:
        c = self.cfg
        room = min(c.guide_max_tokens, c.guide_max_len - len(self.tok(prompt, add_special_tokens=False).input_ids))
        if room < 16:
            return "", "too long", 0
        body = json.dumps({"model": c.guide_name, "prompt": prompt, "max_tokens": room, "temperature": c.guide_temperature,
                           "top_p": c.guide_top_p, "top_k": c.guide_top_k}).encode()
        err = None
        for attempt in range(3):
            try:
                req = urllib.request.Request(c.guide_url + "/v1/completions", data=body,
                                             headers={"Content-Type": "application/json"})
                with self.http.open(req, timeout=c.guide_timeout) as r:
                    out = json.loads(r.read())
                ch = out["choices"][0]
                return ch["text"], ch.get("finish_reason") or "stop", int((out.get("usage") or {}).get("completion_tokens", 0))
            except Exception as e:  # the server busy, restarting or gone: try again, then give up on this message
                err = e
                time.sleep(2 * (attempt + 1))
        return "", f"error: {type(err).__name__}: {str(err)[:200]}", 0

    def rewrite(self, users: list[str]) -> list[tuple[str, str, int]]:
        """(reply, finish reason: "stop", "length", "too long" or "error: ...", tokens) for each user message."""
        from concurrent.futures import ThreadPoolExecutor

        if not users:
            return []
        with ThreadPoolExecutor(min(self.cfg.guide_workers, len(users))) as ex:
            return list(ex.map(self._one, [self.render(u) for u in users]))


# --------------------------------------------------------------------------- rewards and advantages
def rewards_and_advantages(groups: list[list[dict]], cfg: RLConfig) -> None:
    """Fill each sample record's "reward" and "adv" (a list, one value per sampled token) in place. A record has: n_tokens,
    invalid, right, and, when the judge read it, first_tok (the token index where its first doubted step starts, or None)
    and doubted (the token ranges [a, b) of all its doubted steps)."""
    local = cfg.right_flag_mode == "steps"
    for g in groups:
        for r in g:
            if r["invalid"]:
                r["reward"] = cfg.reward_invalid
            elif r["right"]:
                r["reward"] = 1.0 - (cfg.flag_penalty if r.get("first_tok") is not None and not local else 0.0)
            else:
                r["reward"] = 0.0
        mean = sum(r["reward"] for r in g) / len(g)
        for r in g:
            base, n = r["reward"] - mean, r["n_tokens"]
            e = r.get("first_tok")
            if r["right"] and not r["invalid"]:
                adv = [base] * n
                if local:
                    for a, b in r.get("doubted") or []:
                        adv[max(a, 0):min(b, n)] = [min(base, 0.0) - cfg.flag_step_penalty] * max(0, min(b, n) - max(a, 0))
                r["adv"] = adv
            elif e is not None:             # wrong, or invalid and read by the judge
                e = min(max(e, 0), n)
                r["adv"] = [max(base, 0.0)] * e + [base - cfg.error_penalty] * (n - e)
            else:
                r["adv"] = [base] * n


def usable(r: dict) -> bool:
    """A right answer that counts: right, finished and not looping."""
    return bool(r["right"]) and not r["invalid"]


def judge_records(recs: list[dict], judge, cfg: RLConfig, tb: TokenBytes) -> int:
    """The step judge over each record's text, after its prefix if it has one (rec["prefix"]: what the student went on
    from), cut into steps as one solution. Fills spans, steps and p, and from the doubted steps that start in the sampled
    text: first_step, first_tok (the sampled token where the first of them starts) and doubted (their token ranges). A step
    that starts in the prefix is not the student's, even when a short first paragraph of its was joined to it. With the
    9B's rewrites in the prefix (rec["rws"], character spans), rw_doubted says for each whether a doubted step overlaps it.
    Returns the judge's tokens."""
    todo, spans = [], []
    for rec in recs:
        sp = split_steps(rec.get("prefix", "") + rec["text"], cfg.max_steps_judged) if cfg.judge_invalid or not rec["invalid"] \
            else []
        if sp:
            todo.append(rec)
            spans.append(sp)
    if not todo:
        return 0
    scores, n = judge.score([(rec["problem"], rec["answer"], [(rec.get("prefix", "") + rec["text"])[s:e] for s, e in sp])
                             for rec, sp in zip(todo, spans)])
    for rec, sp, p in zip(todo, spans, scores):
        off = len(rec.get("prefix", ""))
        rec["spans"], rec["steps"], rec["p"] = [list(x) for x in sp], len(sp), [round(x, 4) for x in p]
        bad = [k for k, x in enumerate(p) if x < cfg.judge_threshold]
        own = [k for k in bad if sp[k][0] >= off]
        rec["first_step"], rec["first_tok"], rec["doubted"] = (own[0] if own else None), None, []
        if own:
            starts = tb.starts(rec["ids"])

            def at(k: int) -> int:
                return token_at(starts, rec["text"], sp[k][0] - off)

            rec["first_tok"] = at(own[0])
            rec["doubted"] = [(at(k), at(k + 1) if k + 1 < len(sp) else rec["n_tokens"]) for k in own]
        if rec.get("rws"):
            rec["rw_doubted"] = [any(sp[k][0] < b and sp[k][1] > a for k in bad) for a, b in rec["rws"]]
    return n


# --------------------------------------------------------------------------- B1: extra rollouts for the all-wrong groups
def extra_rollouts(cfg: RLConfig, step: int, groups: list[list[dict]], rows: list[dict], prompts: list[list[int]], sampler,
                   judge, guide, pool, tok, tb: TokenBytes, stop_ids: list[int]):
    """The extra rollouts of extra_mode (the module's docstring) for the groups with no right answer. Returns (sets, sft,
    stats, times, replies): a set is {group, round, prompt (the tokens sampled from), prefix, rws, rewrites, recs}, its
    records graded on their own text, judged with the prefix and given advantages within the set; sft holds a Scored for
    each rewrite that led to a right answer the judge did not doubt it in; replies are the 9B's, for the dump."""
    from .guide_pilot import fast_user, leaks, parse_rewrite

    rng = random.Random(cfg.seed * 1_000_003 + step)
    rounds = range(1, cfg.extra_rounds + 1)
    st = {"x_eligible": 0, "x_no_candidate": 0, "x_short": 0, **{f"x_sets{k}": 0 for k in rounds},
          **{f"x_rescued{k}": 0 for k in rounds}}
    if cfg.extra_mode == "guide":
        st |= {"g_err": 0, "g_tokens": 0, **{f"g_{x}{k}": 0 for k in rounds for x in ("req", "ok", "leak", "fail")}}
    tim = {"t_guide": 0.0, "t_xsample": 0.0, "t_xjudge": 0.0}
    sets, replies, rid = [], [], [0]
    eligible = [gi for gi, g in enumerate(groups) if not any(usable(r) for r in g)]
    st["x_eligible"] = len(eligible)

    def guided(reqs: list[dict], rnd: int) -> list[dict]:
        """The 9B's rewrites of reqs ({group, base: the text before the step, steps, k: the step, 0-based, rws, rewrites})
        -> the sets to go on from."""
        if not reqs:
            return []
        t = time.time()
        got = guide.rewrite([fast_user(rows[q["group"]]["problem"], rows[q["group"]]["answer"], q["steps"], q["k"] + 1)
                             for q in reqs])
        parsed = [parse_rewrite(text) if finish == "stop" else {"ok": False, "why": finish} for text, finish, _ in got]
        found = iter(pool_map(pool, leaks, [(p["corrected"], rows[q["group"]]["answer"]) for q, p in zip(reqs, parsed) if p["ok"]]))
        jobs = []
        for q, p, (text, finish, n) in zip(reqs, parsed, got):
            leak = bool(next(found)) if p["ok"] else False
            st[f"g_req{rnd}"] += 1
            st["g_tokens"] += n
            st["g_err"] += finish.startswith("error")
            st[f"g_ok{rnd}"] += p["ok"] and not leak
            st[f"g_leak{rnd}"] += leak
            st[f"g_fail{rnd}"] += not p["ok"]
            replies.append({"kind": "reply", "round": rnd, "group": q["group"], "id": rows[q["group"]].get("id"),
                            "step": q["k"] + 1, "reply": text, "finish": finish, "tokens": n, "ok": p["ok"] and not leak,
                            "leak": leak, "why": p.get("why", "")})
            if not p["ok"] or leak:
                continue
            w = p["corrected"].strip()
            base_ids = tok(q["base"], add_special_tokens=False).input_ids if q["base"] else []
            w_ids = tok(w + "\n\n", add_special_tokens=False).input_ids
            room = cfg.max_new_tokens - len(base_ids) - len(w_ids)
            if room < cfg.extra_min_room:
                st["x_short"] += 1
                continue
            rid[0] += 1
            a, g = len(q["base"]), q["group"]
            jobs.append({"group": g, "round": rnd, "prompt": prompts[g] + base_ids + w_ids, "prefix": q["base"] + w + "\n\n",
                         "room": room, "rws": q["rws"] + [(a, a + len(w))],
                         "rewrites": q["rewrites"] + [{"rid": rid[0], "prompt": prompts[g] + base_ids, "ids": w_ids}]})
        tim["t_guide"] += time.time() - t
        return jobs

    def sample(jobs: list[dict], rnd: int) -> list[dict]:
        if not jobs:
            return []
        t = time.time()
        outs = sampler.sample([j["prompt"] for j in jobs], cfg.extra_samples, cfg.temperature, [j["room"] for j in jobs],
                              stop_ids)
        tim["t_xsample"] += time.time() - t
        new, items = [], []
        for j, group in zip(jobs, outs):
            r0 = rows[j["group"]]
            recs = []
            for s in group:
                text = tok.decode(s.ids, skip_special_tokens=True)
                recs.append({"kind": cfg.extra_mode, "round": rnd, "group": j["group"], "id": r0.get("id"),
                             "problem": r0["problem"], "answer": r0["answer"], "prefix": j["prefix"], "rws": j["rws"],
                             "text": text, "ids": s.ids, "vlp": s.logprobs, "finish": s.finish, "n_tokens": len(s.ids),
                             "loop": bool(looping(s.ids))})
                items.append((text, r0["answer"], float(r0.get("rel_tol", 0.0)), True))
            new.append({**j, "recs": recs})
        flat = [r for s in new for r in s["recs"]]
        for rec, (pred, ok) in zip(flat, grade_all(pool, items)):
            rec["pred"], rec["right"] = pred, ok
            rec["invalid"] = rec["finish"] == "length" or rec["loop"] or pred is None
        if cfg.judge_mode == "first_error":
            t = time.time()
            st["x_judge_tokens"] = st.get("x_judge_tokens", 0) + judge_records(flat, judge, cfg, tb)
            tim["t_xjudge"] += time.time() - t
        rewards_and_advantages([s["recs"] for s in new], cfg)
        st[f"x_sets{rnd}"] += len(new)
        st[f"x_rescued{rnd}"] += sum(any(usable(r) for r in s["recs"]) for s in new)
        return new

    def fresh(gi: int, rnd: int) -> dict:
        return {"group": gi, "round": rnd, "prompt": prompts[gi], "prefix": "", "room": cfg.max_new_tokens, "rws": [],
                "rewrites": []}

    if cfg.extra_mode == "fresh":
        jobs = [fresh(gi, 1) for gi in eligible]
    else:
        reqs = []
        for gi in eligible:
            cands = [r for r in groups[gi] if not r["right"] and not r["invalid"] and r.get("first_step") is not None
                     and r.get("steps", 0) >= 2]
            if not cands:
                st["x_no_candidate"] += 1
                continue
            r = rng.choice(cands)
            sp = r["spans"]
            reqs.append({"group": gi, "base": r["text"][:sp[r["first_step"]][0]], "steps": [r["text"][a:b] for a, b in sp],
                         "k": r["first_step"], "rws": [], "rewrites": []})
        jobs = guided(reqs, 1)
    for rnd in rounds:
        new = sample(jobs, rnd)
        sets += new
        failed = [s for s in new if not any(usable(r) for r in s["recs"])]
        if rnd == cfg.extra_rounds or not failed:
            break
        if cfg.extra_mode == "fresh":
            jobs = [fresh(s["group"], rnd + 1) for s in failed]
            continue
        reqs = []
        for s in failed:        # a wrong continuation with a doubted step of its own (judge_records)
            cands = [c for c in s["recs"] if not c["right"] and not c["invalid"] and c.get("first_step") is not None]
            if not cands:
                st["x_no_candidate"] += 1
                continue
            c = rng.choice(cands)
            full, sp = c["prefix"] + c["text"], c["spans"]
            reqs.append({"group": s["group"], "base": full[:sp[c["first_step"]][0]], "steps": [full[a:b] for a, b in sp],
                         "k": c["first_step"], "rws": s["rws"], "rewrites": s["rewrites"]})
        jobs = guided(reqs, rnd + 1)

    sft, done = [], set()
    for s in sets:
        for i, w in enumerate(s["rewrites"]):
            if w["rid"] not in done and any(usable(r) and not (r.get("rw_doubted") or [False] * len(s["rws"]))[i]
                                            for r in s["recs"]):
                done.add(w["rid"])
                sft.append(Scored(w["prompt"], w["ids"], [], [cfg.sft_weight] * len(w["ids"]), s["group"], kind="sft"))
    if cfg.extra_mode == "guide":
        st["g_tokens"] = st["g_tokens"] / max(1, sum(st[f"g_req{k}"] for k in rounds))
    return sets, sft, st, tim, replies


# --------------------------------------------------------------------------- loss
def policy_loss(model, batch: list[Scored], W: torch.Tensor, norm: float, cfg: RLConfig, device: str, dtype, pad_id: int):
    """(loss to backward, per-token trainer log-probs of the sampled tokens, per-token importance weights), for one
    micro-batch. Rows are right-padded with no mask, which is exact for a causal model."""
    L = max(len(s.prompt) + len(s.ids) for s in batch)
    ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
    rows, cols, tgt, adv, vlp = [], [], [], [], []
    for j, s in enumerate(batch):
        seq = s.prompt + s.ids
        ids[j, :len(seq)] = torch.tensor(seq)
        P = len(s.prompt)
        rows += [j] * len(s.ids)
        cols += list(range(P - 1, P - 1 + len(s.ids)))     # position t predicts token t + 1
        tgt += s.ids
        adv += s.adv
        vlp += s.vlp if len(s.vlp) == len(s.ids) else [float("nan")] * len(s.ids)
    ids = ids.to(device)
    with autocast_ctx(device, dtype):
        h = model(ids)
    hs = h[torch.tensor(rows, device=device), torch.tensor(cols, device=device)]
    tgt = torch.tensor(tgt, device=device)
    coef = torch.tensor(adv, device=device, dtype=torch.float32) / norm
    vlp = torch.tensor(vlp, device=device, dtype=torch.float32)

    def chunk(hc, tc, ac, vc):
        with torch.autocast(device.split(":")[0], enabled=False):
            logits = F.linear(hc.float(), W)
        ce = F.cross_entropy(logits, tc, reduction="none")
        w = torch.exp(-ce.detach() - vc).clamp(max=cfg.tis_cap)
        w = torch.where(torch.isnan(w), torch.ones_like(w), w)
        return (ac * w * ce).sum(), ce.detach(), w.detach()

    total, ces, ws = 0.0, [], []
    for i in range(0, hs.size(0), cfg.loss_chunk):
        sl = slice(i, i + cfg.loss_chunk)
        if torch.is_grad_enabled():
            part, ce, w = checkpoint(chunk, hs[sl], tgt[sl], coef[sl], vlp[sl], use_reentrant=False)
        else:
            part, ce, w = chunk(hs[sl], tgt[sl], coef[sl], vlp[sl])
        total = total + part
        ces.append(ce)
        ws.append(w)
    return total, -torch.cat(ces), torch.cat(ws)


def micro_batches(seqs: list[Scored], budget: int) -> list[list[int]]:
    idx = sorted(range(len(seqs)), key=lambda i: len(seqs[i].prompt) + len(seqs[i].ids))
    out, cur = [], []
    for i in idx:
        n = len(seqs[i].prompt) + len(seqs[i].ids)
        if cur and (len(cur) + 1) * n > budget:
            out.append(cur)
            cur = []
        cur.append(i)
    return out + [cur] if cur else out


# --------------------------------------------------------------------------- the run
def evaluate_dev(sampler, pool, dev: list[dict], prompts: list[list[int]], tok, cfg: RLConfig, stop_ids,
                 path: str | None = None) -> dict:
    """Greedy answers to the dev problems, graded as run_eval grades; each problem's result goes to `path` (JSON lines)."""
    t = time.time()
    outs = sampler.greedy(prompts, cfg.max_new_tokens, stop_ids)
    texts = [tok.decode(o.ids, skip_special_tokens=True) for o in outs]
    graded = grade_all(pool, [(x, r["answer"], float(r.get("rel_tol", 0.0)), False) for x, r in zip(texts, dev)])
    loops = [bool(looping(o.ids)) for o in outs]
    if path:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path + ".part", "w") as f:
            for r, o, (pred, ok), lp in zip(dev, outs, graded, loops):
                f.write(json.dumps({"id": r.get("id"), "right": bool(ok), "pred": pred, "tokens": len(o.ids),
                                    "cut": o.finish == "length", "loop": lp}) + "\n")
        os.replace(path + ".part", path)
    n = len(dev)
    return {"eval/dev_acc": sum(ok for _, ok in graded) / n,
            "eval/dev_tokens": sum(len(o.ids) for o in outs) / n,
            "eval/dev_cut": sum(o.finish == "length" for o in outs) / n,
            "eval/dev_loop": sum(loops) / n,
            "eval/seconds": round(time.time() - t, 1)}


def dump_samples(path: str, recs: list[dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with gzip.open(path + ".part", "wt") as f:
        for r in recs:
            adv = {"adv_first": r["adv"][:1], "adv_last": r["adv"][-1:]} if "adv" in r else {}
            f.write(json.dumps({k: v for k, v in r.items() if k != "adv"} | adv) + "\n")
    os.replace(path + ".part", path)


def degraded(ev: dict, first: dict | None, cfg: RLConfig) -> str:
    """Why the run should end after this evaluation (dev looping or accuracy past their limits), or ""."""
    if not first:
        return ""
    if cfg.stop_loop_factor > 0 and ev["eval/dev_loop"] > cfg.stop_loop_factor * max(first["eval/dev_loop"], 0.01):
        return f"dev looping rose from {first['eval/dev_loop']:.3f} to {ev['eval/dev_loop']:.3f}"
    if cfg.stop_acc_drop > 0 and ev["eval/dev_acc"] < first["eval/dev_acc"] - cfg.stop_acc_drop:
        return f"dev accuracy fell from {first['eval/dev_acc']:.3f} to {ev['eval/dev_acc']:.3f}"
    return ""


def nll_stop(nlls: list[float], cfg: RLConfig) -> str:
    """Why the run should end for its NLL per step (the mean of the last 10 below stop_min_nll, or below stop_nll_frac times
    the mean of the first 10), or ""."""
    if len(nlls) < 10:
        return ""
    last = sum(nlls[-10:]) / 10
    if cfg.stop_min_nll > 0 and last < cfg.stop_min_nll:
        return f"the mean NLL of the last 10 steps fell to {last:.3f}"
    first = sum(nlls[:10]) / 10
    if cfg.stop_nll_frac > 0 and len(nlls) >= 20 and last < cfg.stop_nll_frac * first:
        return (f"the mean NLL of the last 10 steps fell to {last:.3f}, below {cfg.stop_nll_frac} times the first 10 steps' "
                f"{first:.3f}")
    return ""


def lp_stop(diffs: list[float], cfg: RLConfig) -> str:
    """Why the run should end because vLLM's log-probabilities drifted from the trainer's (its copy of the weights is off),
    or ""."""
    if cfg.stop_lp_diff > 0 and len(diffs) >= 5 and sum(diffs[-5:]) / 5 > cfg.stop_lp_diff:
        return (f"vLLM's log-probabilities drifted from the trainer's: mean |difference| {sum(diffs[-5:]) / 5:.3f} over the "
                f"last 5 steps")
    return ""


def export(model, tok, out_dir: str, step: int) -> None:
    """The bf16 export in out_dir/hf, written next to it and swapped in whole, so a copy taken meanwhile is never half old and
    half new; then its step in out_dir/hf_step."""
    from .sft import export_hf

    final, new, old = (os.path.join(out_dir, d) for d in ("hf", "hf.new", "hf.old"))
    for d in (new, old):
        if os.path.isdir(d):
            shutil.rmtree(d)
    export_hf(model, tok, new)
    if os.path.isdir(final):
        os.rename(final, old)
    os.rename(new, final)
    if os.path.isdir(old):
        shutil.rmtree(old)
    with open(os.path.join(out_dir, "hf_step.part"), "w") as f:
        f.write(f"{step}\n")
    os.replace(os.path.join(out_dir, "hf_step.part"), os.path.join(out_dir, "hf_step"))


def train(cfg: RLConfig, sampler=None, judge=None, pool=None, guide=None) -> None:
    """sampler, judge and guide stand in for vLLM, the 9B judge and the 9B's server in tests (tests/test_rl.py)."""
    if cfg.temperature != 1.0:
        raise SystemExit("temperature must be 1: vLLM returns log-probabilities of the raw distribution")
    if cfg.judge_mode not in ("first_error", "off"):
        raise SystemExit(f"judge_mode must be first_error or off, not {cfg.judge_mode!r}")
    if cfg.right_flag_mode not in ("reward", "steps"):
        raise SystemExit(f"right_flag_mode must be reward or steps, not {cfg.right_flag_mode!r}")
    if cfg.extra_mode not in ("off", "guide", "fresh"):
        raise SystemExit(f"extra_mode must be off, guide or fresh, not {cfg.extra_mode!r}")
    if cfg.extra_mode == "guide" and cfg.judge_mode != "first_error":
        raise SystemExit("extra_mode=guide rewrites the judge's first doubted step: it needs judge_mode=first_error")
    device = pick_device(cfg.device)
    dtype = pick_dtype("auto", device)
    set_seed(cfg.seed)
    if device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    from transformers import AutoTokenizer

    from .sft import load_model

    tok = AutoTokenizer.from_pretrained(cfg.model)
    stop_ids = end_token_ids(tok)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else stop_ids[-1]
    tb = TokenBytes(tok)
    own_pool = pool is None and cfg.grade_workers > 0
    if own_pool:
        pool = mp.get_context("spawn").Pool(cfg.grade_workers)
    t0 = time.time()
    if sampler is None:
        sampler = VLLMSampler(cfg.model, cfg.max_prompt_tokens + cfg.max_new_tokens, cfg.vllm_gpu_mem, cfg.vllm_max_seqs, cfg.seed,
                              cfg.vllm_eager)
        torch.set_default_dtype(torch.float32)
        print(f"vLLM ready in {time.time() - t0:.0f} s", flush=True)
    model = load_model(cfg.model, cfg.precision, device).to(device)
    model.train()
    print(f"trainer: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params, {type(model).__name__} "
          f"({getattr(model.config, 'precision', '?')}), device={device}", flush=True)
    optimizer = configure_optimizer(model, cfg.lr, cfg.weight_decay, (0.9, 0.95), device)

    dev = read_jsonl(cfg.dev)[:cfg.dev_rows] if cfg.dev and cfg.dev_rows > 0 else []
    dev_prompts = [tok(format_prompt(r["problem"], MATH_INSTRUCTION)).input_ids for r in dev]
    rows = [r for r in read_jsonl(cfg.problems) if r.get("answer") not in (None, "")]
    order = list(range(len(rows)))
    random.Random(cfg.seed).shuffle(order)
    if cfg.check_sync:
        print(check_sync(sampler, model, dev_prompts[:8] or [tok(format_prompt("What is 1+1?")).input_ids] * 8, stop_ids),
              flush=True)
    if judge is None and cfg.judge_mode != "off":
        from .rl_judge import StepJudge

        t = time.time()
        judge = StepJudge(cfg.judge, device, cfg.judge_batch_tokens)
        print(f"judge {cfg.judge} ready in {time.time() - t:.0f} s", flush=True)
    if guide is None and cfg.extra_mode == "guide":
        guide = GuideClient(cfg)
        print(f"guide server at {cfg.guide_url} answers", flush=True)
    logger = RunLogger(cfg.out_dir, cfg, cfg.wandb, cfg.wandb_project, cfg.run_name)
    W = model.lm_head.weight
    norm = cfg.prompts_per_step * cfg.samples_per_prompt * cfg.norm_tokens
    eval_path = lambda s: os.path.join(cfg.out_dir, "eval", f"step_{s:04d}.jsonl")
    first_eval = None
    if dev and cfg.eval_interval > 0:
        first_eval = evaluate_dev(sampler, pool, dev, dev_prompts, tok, cfg, stop_ids, eval_path(cfg.start_step))
        logger.log(first_eval, step=cfg.start_step)

    pos, done = cfg.skip_problems + cfg.start_step * cfg.prompts_per_step, cfg.start_step
    nlls, lpd, low, dead, failed = [], [], 0, 0, ""
    for step in range(cfg.start_step, cfg.steps):
        tim = {}
        lr = lr_at(step - cfg.start_step, cfg.steps - cfg.start_step, cfg.lr, cfg.warmup_steps, 1.0, 1.0)
        for g in optimizer.param_groups:
            g["lr"] = lr
        batch_rows, prompts = [], []
        while len(batch_rows) < cfg.prompts_per_step:
            if pos >= len(order):
                pos %= len(order)
                random.Random(cfg.seed + step).shuffle(order)
            r = rows[order[pos]]
            pos += 1
            p = tok(format_prompt(r["problem"], MATH_INSTRUCTION)).input_ids
            if len(p) <= cfg.max_prompt_tokens:
                batch_rows.append(r)
                prompts.append(p)

        t = time.time()
        outs = sampler.sample(prompts, cfg.samples_per_prompt, cfg.temperature, cfg.max_new_tokens, stop_ids)
        tim["t_sample"] = time.time() - t
        t = time.time()
        recs, items = [], []
        for gi, (r, group) in enumerate(zip(batch_rows, outs)):
            for s in group:
                text = tok.decode(s.ids, skip_special_tokens=True)
                recs.append({"group": gi, "id": r.get("id"), "problem": r["problem"], "answer": r["answer"], "text": text,
                             "ids": s.ids, "vlp": s.logprobs, "finish": s.finish, "n_tokens": len(s.ids),
                             "loop": bool(looping(s.ids))})
                items.append((text, r["answer"], float(r.get("rel_tol", 0.0)), True))
        for rec, (pred, ok) in zip(recs, grade_all(pool, items)):
            rec["pred"], rec["right"] = pred, ok
            rec["invalid"] = rec["finish"] == "length" or rec["loop"] or pred is None
        tim["t_grade"] = time.time() - t

        judged_tokens = 0
        if cfg.judge_mode == "first_error":
            t = time.time()
            judged_tokens = judge_records(recs, judge, cfg, tb)
            tim["t_judge"] = time.time() - t
        groups = [[rec for rec in recs if rec["group"] == gi] for gi in range(len(batch_rows))]
        rewards_and_advantages(groups, cfg)
        sets, sft, xst, replies = [], [], {}, []
        if cfg.extra_mode != "off":
            sets, sft, xst, xtim, replies = extra_rollouts(cfg, step, groups, batch_rows, prompts, sampler, judge, guide, pool,
                                                           tok, tb, stop_ids)
            tim.update(xtim)

        t = time.time()
        seqs = [Scored(prompts[rec["group"]], rec["ids"], rec["vlp"], rec["adv"], rec["group"])
                for rec in recs if rec["n_tokens"] > 0 and any(a != 0.0 for a in rec["adv"])]
        n_main = len(seqs)
        seqs += [Scored(x["prompt"], rec["ids"], rec["vlp"], rec["adv"], x["group"], kind="extra")
                 for x in sets for rec in x["recs"] if rec["n_tokens"] > 0 and any(a != 0.0 for a in rec["adv"])]
        n_extra = len(seqs) - n_main
        seqs += sft
        per = {k: {"lp": [], "w": [], "v": []} for k in ("main", "extra", "sft")}      # per-token, by kind of sequence
        for mb in micro_batches(seqs, cfg.micro_batch_tokens):
            part = [seqs[i] for i in mb]
            loss, lp, w = policy_loss(model, part, W, norm, cfg, device, dtype, pad_id)
            loss.backward()
            lp, w, k = lp.float().cpu(), w.float().cpu(), 0
            for s in part:
                n = len(s.ids)
                per[s.kind]["lp"].append(lp[k:k + n])
                per[s.kind]["w"].append(w[k:k + n])
                per[s.kind]["v"].append(torch.tensor(s.vlp if len(s.vlp) == n else [float("nan")] * n, dtype=torch.float32))
                k += n
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)) if seqs else 0.0
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        tim["t_train"] = time.time() - t
        t = time.time()
        sampler.load_weights(vllm_weights(model))
        tim["t_sync"] = time.time() - t

        n = len(recs)
        right = [r for r in recs if r["right"] and not r["invalid"]]
        wrong = [r for r in recs if not r["right"] and not r["invalid"]]
        rec = {"lr": lr, "reward": sum(r["reward"] for r in recs) / n, "acc": len(right) / n,
               "invalid": sum(r["invalid"] for r in recs) / n, "cut": sum(r["finish"] == "length" for r in recs) / n,
               "loop": sum(r["loop"] for r in recs) / n, "no_box": sum(r["pred"] is None for r in recs) / n,
               "tokens": sum(r["n_tokens"] for r in recs) / n,
               "all_wrong": sum(all(not r["right"] or r["invalid"] for r in g) for g in groups) / len(groups),
               "all_right": sum(all(r["right"] and not r["invalid"] for r in g) for g in groups) / len(groups),
               "signal": sum(any(a != 0.0 for r in g for a in r["adv"]) for g in groups) / len(groups),
               "trained_seqs": n_main, "grad_norm": gn}
        cat = {k: {x: torch.cat(v[x]) for x in v} for k, v in per.items() if v["lp"]}
        if "main" in cat:
            lp, w, v = cat["main"]["lp"], cat["main"]["w"], cat["main"]["v"]
            ok = ~torch.isnan(v)
            rec["nll"] = float(-lp.mean())
            if ok.any():
                d = (lp[ok] - v[ok]).abs()
                rec["lp_diff"], rec["lp_diff_p99"] = float(d.mean()), float(d.quantile(0.99))
            rec["tis_clipped"] = float((w >= cfg.tis_cap).float().mean())
            rec["tis_mean"] = float(w.mean())
        if cfg.judge_mode == "first_error":
            rec["judge_tokens"] = judged_tokens
            rec["right_flagged"] = sum(r.get("first_step") is not None for r in right) / max(1, len(right))
            rec["wrong_located"] = sum(r.get("first_step") is not None for r in wrong) / max(1, len(wrong))
            located = [r["first_step"] / max(1, r["steps"]) for r in wrong if r.get("first_step") is not None]
            if located:
                rec["first_err_frac"] = sum(located) / len(located)
            if cfg.judge_invalid:
                inval = [r for r in recs if r["invalid"]]
                rec["invalid_located"] = sum(r.get("first_step") is not None for r in inval) / max(1, len(inval))
        advs = [a for r in recs for a in r["adv"]]
        rec["tok_up"] = sum(a > 0 for a in advs) / max(1, len(advs))
        rec["tok_down"] = sum(a < 0 for a in advs) / max(1, len(advs))
        if cfg.extra_mode != "off":
            xr = [r for x in sets for r in x["recs"]]
            rec.update(xst)
            rec["x_rollouts"] = len(xr)
            rec["x_acc"] = sum(usable(r) for r in xr) / max(1, len(xr))
            rec["x_invalid"] = sum(r["invalid"] for r in xr) / max(1, len(xr))
            rec["x_rescued"] = sum(xst[f"x_rescued{k}"] for k in range(1, cfg.extra_rounds + 1)) / max(1, xst["x_eligible"])
            rec["x_trained"], rec["sft_n"], rec["sft_tokens"] = n_extra, len(sft), sum(len(s.ids) for s in sft)
            if "extra" in cat:
                rec["x_nll"] = float(-cat["extra"]["lp"].mean())
            if "sft" in cat:
                rec["sft_nll"] = float(-cat["sft"]["lp"].mean())
        rec.update({k: round(v, 1) for k, v in tim.items()})
        if device.startswith("cuda"):
            rec["gpu_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 1)
        logger.log(rec, step=step + 1)
        done = step + 1
        if "nll" in rec:
            nlls.append(rec["nll"])
        if "lp_diff" in rec:
            lpd.append(rec["lp_diff"])
        asked = sum(xst.get(f"g_req{k}", 0) for k in range(1, cfg.extra_rounds + 1))
        if asked:
            dead = dead + 1 if xst["g_err"] == asked else 0

        reason, keep = "", True             # why the run ends after this step; keep: export this step's weights
        if cfg.max_hours > 0 and time.time() - t0 > cfg.max_hours * 3600:
            reason = f"past the time limit of {cfg.max_hours} h"
        if dead >= 3:
            reason = failed = "the guide server stopped answering: every request of the last 3 steps failed"
        bad = nll_stop(nlls, cfg) or lp_stop(lpd, cfg)
        if bad:
            reason, keep = bad, False
        last = step == cfg.steps - 1 or bool(reason)
        if dev and cfg.eval_interval > 0 and ((step + 1) % cfg.eval_interval == 0 or last):
            ev = evaluate_dev(sampler, pool, dev, dev_prompts, tok, cfg, stop_ids, eval_path(step + 1))
            logger.log(ev, step=step + 1)
            why = degraded(ev, first_eval, cfg)
            if why.startswith("dev accuracy"):
                low += 1
                if low < cfg.stop_acc_evals:
                    print(f"after step {step + 1}: {why} ({low} of {cfg.stop_acc_evals} evaluations in a row)", flush=True)
                    why = ""
            else:
                low = 0
            if why:
                reason, keep, last = why, False, True
        if cfg.sample_interval > 0 and ((step - cfg.start_step) % cfg.sample_interval == 0 or last):
            dump_samples(os.path.join(cfg.out_dir, "samples", f"step_{step + 1:04d}.jsonl.gz"),
                         [{k: v for k, v in r.items() if k not in ("ids", "vlp")} for r in recs])
            if sets or replies:
                dump_samples(os.path.join(cfg.out_dir, "samples", f"step_{step + 1:04d}_extra.jsonl.gz"),
                             [{k: v for k, v in r.items() if k not in ("ids", "vlp")} for x in sets for r in x["recs"]]
                             + replies)
        if keep and (last or (cfg.save_interval > 0 and (step + 1) % cfg.save_interval == 0)):
            export(model, tok, cfg.out_dir, step + 1)
            print(f"exported step {step + 1} to {cfg.out_dir}/hf", flush=True)
        if reason:
            print(f"stopping after step {step + 1}: {reason}"
                  + ("" if keep else f"; {cfg.out_dir}/hf keeps the export before"), flush=True)
            break
    if own_pool:
        pool.close()
    print(f"done: {done - cfg.start_step} steps in {(time.time() - t0) / 3600:.2f} h", flush=True)
    if failed:
        raise SystemExit(failed)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", nargs="?", default=None)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()
    train(load_config(RLConfig, args.config, args.set))


if __name__ == "__main__":
    main()
