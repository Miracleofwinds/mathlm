"""Generate solutions at scale with vLLM: sharded, resumable, and split across GPUs or VMs. The writer is a teacher, or the
student itself, whose own samples are what on-policy distillation trains on.

    python -m mathlm.data.gen_corpus --problems data/pool/corpus.jsonl --out-dir OUT --config fp8_s16 --n 2
    for i in 0 1 2 3; do                                                       # one process per GPU
        CUDA_VISIBLE_DEVICES=$i python -m mathlm.data.gen_corpus --problems ... --out-dir OUT --worker $i --num-workers 4 &
    done; wait
    python -m mathlm.data.gen_corpus --problems stage2_dev.jsonl --out-dir OUT --teacher out/midtrain2_545m/hf \\
        --config bf16_s16 --n 1 --temperature 1 --top-p 1 --shard-size 10000        # the student's samples
    python -m mathlm.data.gen_corpus --problems cont.jsonl --out-dir OUT --config fp8_s16 --n 1 \\
        --max-new-tokens 0 --max-model-len 32768 --loop-guard --max-hours 6.5      # finish the solutions cut at 1,024

The problems are cut into shards of --shard-size rows. Each worker takes every num_workers-th shard and skips shards that
are done, so a killed run is started again with the same arguments and loses at most the shards in progress; workers on
different machines split one job the same way. --shards START:END limits a run to those shards (END exclusive). A shard
is first written as shard_XXXXX.raw.jsonl.gz once its last sample is written; a background process grades it while the GPU
goes on, then writes shard_XXXXX.jsonl.gz and shard_XXXXX.done (counts, tokens, seconds) and deletes the raw file. Rows
are one per sample: {id, sample, problem, answer, source, solution, pred, correct, new_tokens, finish}, and any other
field of the problem row; filtering (only correct ones, at most k per problem) is left to whoever builds training data
from them. --target-kept-tokens stops starting new shards once the done shards of all workers hold that many tokens of
correct, finished solutions, --max-hours once the run has generated for that long; either way the shards already started
are finished, about one shard more per worker.

The engine (--engine stream, the default) feeds vLLM one sample at a time, keeping --max-inflight of them in it, so the
next shard's samples fill the slots that the last long solutions of a shard leave free, and no shard waits on its longest
sample. --engine batch is the old way: one vLLM call per shard, which waits for the shard's longest solution.

--max-new-tokens 0 sets no limit: a solution may run to the end of --max-model-len. With --loop-guard (mathlm/data/
loop_guard.py) a solution whose tail repeats itself verbatim is stopped and recorded with finish "loop"; it would never
have ended, and in the no-limit benchmark of 2026-11-12 such runaways were 4.9% of the 4B's greedy outputs and 65% of its
tokens. A row of the problems file with a `prefix` (build_continuations.py) is a solution to go on with: the prompt is the
problem's followed by the prefix, the row is one sample (its `sample` is kept), and the solution written is the prefix and
what follows; `prefix_tokens` (the tokens it had) plus the new ones make new_tokens, and cont_tokens counts the new ones.
Sampling the rest of a solution from where it was cut gives what one long sampling run would have given.

Prompts are the teacher's own chat template with thinking off and our \\boxed{} instruction, as in gen_teacher_solutions.py.
When --teacher is one of our exports (a directory with mathlm_config.json), prompts are the SFT format of mathlm/chat.py
with the same instruction, generation stops at <|im_end|> or <|endoftext|>, and each shard's .done file also gets
same_tokens: the share of samples whose text the tokenizer splits into exactly the tokens that were sampled. The teacher
pass (score_teacher.py) tokenizes the text again, so this says how many of its sequences are the student's own.
--config names vLLM settings as in scripts/colab_bench_vllm.py (weights / KV cache / linear-attention state). A row's
`rel_tol` (WebInstruct's decimal answers) lets its answer be off by that share (problem_sets.is_correct).
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import multiprocessing
import os
import time
from array import array
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from ..chat import MATH_INSTRUCTION, end_token_ids, format_prompt
from .gen_teacher_solutions import build_chat_prompts
from .problem_sets import extract_prediction, is_correct, read_jsonl

CONFIGS = {   # weights / KV cache / linear-attention state; the same names as scripts/colab_bench_vllm.py
    "bf16_s32": {},
    "bf16_s16": {"mamba_ssm_cache_dtype": "bfloat16"},
    "fp8_s16": {"quantization": "fp8", "kv_cache_dtype": "fp8", "mamba_ssm_cache_dtype": "bfloat16"},
    "fp8w_s16": {"quantization": "fp8", "mamba_ssm_cache_dtype": "bfloat16"},
}
GENERATED = ("solution", "pred", "correct", "new_tokens", "finish", "cont_tokens", "loop_at", "enum_at")


def is_own_export(model: str) -> bool:
    """One of our exports, which were trained on the SFT format, as scripts/generate.py tells them."""
    return os.path.isfile(os.path.join(model, "mathlm_config.json"))


def build_prompts(tok, model: str, problems: list[str]) -> list[str]:
    if is_own_export(model):
        return [format_prompt(p, MATH_INSTRUCTION) for p in problems]
    return build_chat_prompts(tok, problems)


def same_tokens(tok, texts: list[str], sampled: list[list[int]], ends: list[int]) -> int:
    """How many texts the tokenizer splits into exactly the tokens that were sampled (leaving out the end token)."""
    again = tok(texts, add_special_tokens=False)["input_ids"]
    return sum(a == [i for i in ids if i not in ends] for a, ids in zip(again, sampled))


def shard_path(out_dir: str, s: int, kind: str) -> str:
    return os.path.join(out_dir, f"shard_{s:05d}.{kind}")


def shard_span(text: str, n_shards: int) -> range:
    """The shards named by --shards START:END (END exclusive, either may be left out); all of them for ''."""
    if not text:
        return range(n_shards)
    lo, sep, hi = text.partition(":")
    if not sep:
        raise SystemExit(f"--shards {text!r}: write START:END")
    return range(n_shards)[slice(int(lo) if lo else None, int(hi) if hi else None)]


def kept_tokens(out_dir: str) -> int:
    total = 0
    for p in glob.glob(os.path.join(out_dir, "shard_*.done")):
        with open(p) as f:
            total += json.load(f)["kept_tokens"]
    return total


def grade_shard(out_dir: str, s: int, meta: dict) -> dict:
    """Grade a raw shard, write the graded shard and its .done file, delete the raw one. Runs in a worker process."""
    raw = shard_path(out_dir, s, "raw.jsonl.gz")
    with gzip.open(raw, "rt") as f:
        rows = [json.loads(line) for line in f]
    for r in rows:
        r["pred"] = extract_prediction(r["solution"])
        r["correct"] = is_correct(r["pred"], r["answer"], r.get("rel_tol", 0.0))
    tmp = shard_path(out_dir, s, "jsonl.gz.tmp")
    with gzip.open(tmp, "wt") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, shard_path(out_dir, s, "jsonl.gz"))
    ends = Counter(r["finish"] for r in rows)
    done = {**meta, "shard": s, "samples": len(rows), "problems": len({r["id"] for r in rows}),
            "correct": sum(r["correct"] for r in rows), "cut_at_limit": ends.get("length", 0), "loops": ends.get("loop", 0),
            "ends": dict(ends), "new_tokens": sum(r.get("cont_tokens", r["new_tokens"]) for r in rows),
            "kept_tokens": sum(r["new_tokens"] for r in rows if r["correct"] and r["finish"] == "stop")}
    with open(shard_path(out_dir, s, "done"), "w") as f:
        json.dump(done, f)
    os.remove(raw)
    return done


class Work:
    """One sample to write: its place in its shard, the problem row, the prompt's token ids (with the prefix of a solution
    to go on with), and what has been sampled so far."""
    __slots__ = ("shard", "index", "row", "sample", "prompt_ids", "prefix", "prefix_ids", "ids", "n_new", "texts", "guard")

    def __init__(self, shard, index, row, sample, prompt_ids, prefix="", prefix_ids=(), keep_ids=False, guard=None):
        self.shard, self.index, self.row, self.sample = shard, index, row, sample
        self.prompt_ids, self.prefix = prompt_ids, prefix
        self.prefix_ids = len(prefix_ids)
        self.ids = array("i", prefix_ids) if keep_ids else None      # the solution's tokens, for the guard and same_tokens
        self.n_new = 0
        self.texts: list[str] = []
        self.guard = guard

    @property
    def rid(self) -> str:
        return f"{self.shard}:{self.index}"

    def add(self, token_ids, text: str) -> None:
        self.n_new += len(token_ids)
        self.texts.append(text)
        if self.ids is not None:
            self.ids.extend(token_ids)

    def sampled(self) -> list[int]:
        return list(self.ids[self.prefix_ids:]) if self.ids is not None else []

    def result(self, finish: str) -> dict:
        r = {k: v for k, v in self.row.items() if k != "prefix" and k not in GENERATED}
        r["sample"] = self.sample
        r["solution"] = (self.prefix + "".join(self.texts)).strip()
        r["new_tokens"] = self.row.get("prefix_tokens", 0) + self.n_new
        if "prefix" in self.row:
            r["cont_tokens"] = self.n_new
        r["finish"] = finish
        if self.guard is not None:
            for k in ("loop_at", "enum_at"):
                at = getattr(self.guard, k)
                if at is not None:
                    r[k] = at - self.prefix_ids + self.row.get("prefix_tokens", 0)     # in tokens of the solution
        return r


def stream(engine, works, params_for, max_inflight: int, on_finish, status_s: float = 300.0) -> Counter:
    """Run `works` through a vLLM LLMEngine, at most `max_inflight` at a time, refilling as samples finish. Each finished
    or stopped sample goes to on_finish(work, finish), with finish 'stop', 'length' or 'loop' (stopped by its guard)."""
    from vllm.sampling_params import RequestOutputKind

    running: dict[str, Work] = {}
    totals: Counter = Counter()
    more = True
    t0 = t_last = time.time()
    new_last = 0

    def close(rid: str, finish: str) -> None:
        w = running.pop(rid)
        totals[finish] += 1
        on_finish(w, finish)

    while True:
        while more and len(running) < max_inflight:
            w = next(works, None)
            if w is None:
                more = False
                break
            params = params_for(w)
            params.output_kind = RequestOutputKind.DELTA
            engine.add_request(w.rid, {"prompt_token_ids": w.prompt_ids}, params)
            running[w.rid] = w
        if not running:
            break
        for out in engine.step():
            w = running.get(out.request_id)
            if w is None:                  # stopped by its guard; nothing more is wanted from it
                continue
            c = out.outputs[0]
            w.add(c.token_ids, c.text)
            totals["new_tokens"] += len(c.token_ids)
            if out.finished:
                close(out.request_id, str(c.finish_reason))
            elif w.guard is not None and w.guard.step(w.ids):
                engine.abort_request([out.request_id])
                close(out.request_id, "loop")
        now = time.time()
        if now - t_last >= status_s:
            rate = (totals["new_tokens"] - new_last) / (now - t_last)
            print(f"stream: {len(running):,} samples in vLLM; {rate:,.0f} tokens/s over the last {(now - t_last) / 60:.0f} min; "
                  f"{(now - t0) / 3600:.2f} h in; ended so far: " + ", ".join(f"{k} {v:,}" for k, v in sorted(totals.items())
                                                                         if k != "new_tokens"), flush=True)
            t_last, new_last = now, totals["new_tokens"]
    return totals


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--problems", required=True,
                    help="jsonl with id, problem, answer, source (build_prompt_pool.py), or with a prefix to go on with")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--teacher", default="Qwen/Qwen3.5-4B",
                    help="the model that writes: a hub id, or one of our exports, which gets the SFT prompt format")
    ap.add_argument("--config", default="bf16_s16", choices=sorted(CONFIGS))
    ap.add_argument("--n", type=int, default=2, help="samples per problem (1 for rows with a prefix)")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-new-tokens", type=int, default=1024, help="0: no limit, up to the end of --max-model-len")
    ap.add_argument("--loop-guard", action="store_true", help="stop a solution whose tail repeats itself (loop_guard.py)")
    ap.add_argument("--engine", default="stream", choices=["stream", "batch"])
    ap.add_argument("--max-inflight", type=int, default=0, help="samples kept in vLLM by the stream engine (0: slots + 512)")
    ap.add_argument("--shard-size", type=int, default=20_000, help="rows per shard")
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=1)
    ap.add_argument("--shards", default="", help="only these shards, START:END with END exclusive (either may be left out)")
    ap.add_argument("--target-kept-tokens", type=float, default=0, help="stop starting shards past this many (0: no limit)")
    ap.add_argument("--max-hours", type=float, default=0, help="stop starting shards after generating this long (0: no limit)")
    ap.add_argument("--max-num-seqs", type=int, default=1024, help="sequences vLLM runs at once, memory allowing")
    ap.add_argument("--max-num-batched-tokens", type=int, default=0,
                    help="tokens per vLLM step, the running sequences' and new prompts' together (0: vLLM's default); "
                         "keep it well above --max-num-seqs, or freed slots fill slowly")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    ap.add_argument("--max-model-len", type=int, default=2048)
    ap.add_argument("--graders", type=int, default=4, help="processes that grade finished shards while the GPU goes on")
    ap.add_argument("--status-minutes", type=float, default=5, help="minutes between the stream engine's progress lines")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rows = read_jsonl(args.problems)
    going_on = any("prefix" in r for r in rows)
    if going_on and (args.n != 1 or args.engine != "stream"):
        raise SystemExit("rows with a prefix are one sample each and need the stream engine: --n 1 --engine stream")
    if args.loop_guard and args.engine != "stream":
        raise SystemExit("--loop-guard needs the stream engine")
    n_shards = (len(rows) + args.shard_size - 1) // args.shard_size
    span = shard_span(args.shards, n_shards)
    mine = [s for s in span if s % args.num_workers == args.worker
            and not os.path.exists(shard_path(args.out_dir, s, "done"))]
    own = is_own_export(args.teacher)
    meta = {"teacher": args.teacher, "prompt_format": "sft" if own else "chat_template", "config": args.config, "n": args.n,
            "temperature": args.temperature, "top_p": args.top_p, "max_new_tokens": args.max_new_tokens,
            "max_model_len": args.max_model_len, "loop_guard": args.loop_guard, "engine": args.engine,
            "problems_file": os.path.abspath(args.problems)}
    print(f"{len(rows):,} rows in {n_shards} shards; worker {args.worker} of {args.num_workers} has {len(mine)} to do"
          + (f" in shards {span.start}-{span.stop - 1}" if len(span) < n_shards else ""), flush=True)
    pool = ProcessPoolExecutor(args.graders, mp_context=multiprocessing.get_context("spawn"))   # not forked from vLLM's process
    pending = {s: pool.submit(grade_shard, args.out_dir, s, meta) for s in mine
               if os.path.exists(shard_path(args.out_dir, s, "raw.jsonl.gz"))}       # generated, not yet graded
    todo = [s for s in mine if s not in pending]

    def report(block: bool) -> None:
        for s in [s for s, fut in pending.items() if block or fut.done()]:
            d = pending.pop(s).result()
            print(f"  shard {s}: {d['problems']:,} problems, {d['correct'] / max(1, d['samples']):.1%} correct, "
                  f"{d['cut_at_limit'] / max(1, d['samples']):.1%} cut, {d['loops'] / max(1, d['samples']):.1%} loops, "
                  f"{d['kept_tokens']:,} kept tokens; all done shards hold {kept_tokens(args.out_dir):,}", flush=True)

    def write_raw(s: int, out_rows: list[dict], extra: dict) -> None:
        tmp = shard_path(args.out_dir, s, "raw.jsonl.gz.tmp")
        with gzip.open(tmp, "wt") as f:
            for r in out_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(tmp, shard_path(args.out_dir, s, "raw.jsonl.gz"))
        pending[s] = pool.submit(grade_shard, args.out_dir, s, {**meta, **extra})

    if todo:
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        tok = AutoTokenizer.from_pretrained(args.teacher)
        ends = end_token_ids(tok) if own else []
        no_images = {} if own else {"limit_mm_per_prompt": {"image": 0, "video": 0}}     # our exports are text-only models
        batched = {"max_num_batched_tokens": args.max_num_batched_tokens} if args.max_num_batched_tokens else {}
        llm = LLM(model=args.teacher, dtype="bfloat16", max_model_len=args.max_model_len, max_num_seqs=args.max_num_seqs,
                  gpu_memory_utilization=args.gpu_memory_utilization, seed=args.seed + args.worker, **no_images, **batched,
                  **CONFIGS[args.config])
        t_start = time.time()

        def stop_starting() -> bool:
            report(block=False)
            if args.target_kept_tokens and kept_tokens(args.out_dir) >= args.target_kept_tokens:
                print(f"target of {args.target_kept_tokens:,.0f} kept tokens reached; no new shard is started", flush=True)
                return True
            if args.max_hours and time.time() - t_start >= args.max_hours * 3600:
                print(f"{args.max_hours} h of generation reached; no new shard is started", flush=True)
                return True
            return False

        if args.engine == "batch":
            run_batch(args, llm, tok, rows, todo, own, ends, stop_starting, write_raw, SamplingParams)
        else:
            run_stream(args, llm, tok, rows, todo, own, ends, stop_starting, write_raw, SamplingParams)
    report(block=True)
    pool.shutdown()
    left = [s for s in span if s % args.num_workers == args.worker
            and not os.path.exists(shard_path(args.out_dir, s, "done"))]
    print(f"worker {args.worker}: {len(left)} shards left; all done shards hold {kept_tokens(args.out_dir):,} kept tokens",
          flush=True)


def run_stream(args, llm, tok, rows, todo, own, ends, stop_starting, write_raw, SamplingParams) -> None:
    """The stream engine: shards are fed one after another into one running vLLM engine."""
    guard_on = args.loop_guard
    if guard_on:
        from .loop_guard import Guard, digit_tokens

        digits = digit_tokens(tok)                 # ids past the tokenizer's (unused rows of the embedding) count as no digit
    open_shards: dict[int, dict] = {}
    t_prev, tokens_prev = time.time(), 0
    tokens_all = [0]

    def works():
        for s in todo:
            if stop_starting():
                return
            shard = rows[s * args.shard_size:(s + 1) * args.shard_size]
            prompts = build_prompts(tok, args.teacher, [r["problem"] for r in shard])
            prompt_ids = tok(prompts, add_special_tokens=False)["input_ids"]
            prefixes = [r.get("prefix", "").rstrip("�") for r in shard]          # a cut may split a character
            prefix_ids = (tok(prefixes, add_special_tokens=False)["input_ids"] if any(prefixes) else [[] for _ in shard])
            jobs, n_long = [], 0
            for r, p_ids, x, x_ids in zip(shard, prompt_ids, prefixes, prefix_ids):
                ids = p_ids + x_ids
                if args.max_model_len - len(ids) < 16:                    # vLLM rejects a prompt that leaves no room
                    n_long += 1
                    continue
                samples = [r["sample"]] if "prefix" in r else range(args.n)
                for k in samples:
                    guard = Guard(digits, start=len(x_ids)) if guard_on else None
                    jobs.append(Work(s, len(jobs), r, k, ids, x, x_ids, keep_ids=guard_on or own, guard=guard))
            open_shards[s] = {"rows": [None] * len(jobs), "sampled": [None] * len(jobs) if own else None,
                              "left": len(jobs), "t0": time.time(), "n_long": n_long, "problems": len(shard) - n_long, "new": 0}
            if not jobs:
                finish_shard(s)
            yield from jobs

    def params_for(w: Work):
        room = args.max_model_len - len(w.prompt_ids)
        if args.max_new_tokens:
            room = min(room, args.max_new_tokens - w.row.get("prefix_tokens", 0))
        return SamplingParams(n=1, temperature=args.temperature, top_p=args.top_p, max_tokens=max(1, room),
                              stop_token_ids=ends or None)

    def finish_shard(s: int) -> None:
        nonlocal t_prev, tokens_prev
        st = open_shards.pop(s)
        now = time.time()
        rate = (tokens_all[0] - tokens_prev) / max(1e-9, now - t_prev)
        t_prev, tokens_prev = now, tokens_all[0]
        extra = {"generate_s": round(now - st["t0"], 1), "started": round(st["t0"], 1), "ended": round(now, 1),
                 "skipped_long_prompts": st["n_long"]}
        if own:
            same = same_tokens(tok, [r["solution"] for r in st["rows"]], st["sampled"], ends)
            extra["same_tokens"] = round(same / max(1, len(st["rows"])), 4)
        write_raw(s, st["rows"], extra)
        ended = Counter(r["finish"] for r in st["rows"])
        print(f"shard {s}: {st['problems']:,} problems, {len(st['rows']):,} samples, {st['new']:,} new tokens in "
              f"{now - st['t0']:.0f} s ({rate:,.0f} tokens/s for all samples in vLLM since the last shard); ended "
              + ", ".join(f"{k} {v:,}" for k, v in sorted(ended.items()))
              + (f"; {st['n_long']} prompts too long, skipped" if st["n_long"] else "")
              + (f"; {extra['same_tokens']:.1%} of samples keep their tokens when tokenized again" if own else ""),
              flush=True)

    def on_finish(w: Work, finish: str) -> None:
        st = open_shards[w.shard]
        r = w.result(finish)
        st["rows"][w.index] = r
        st["new"] += w.n_new
        tokens_all[0] += w.n_new
        if own:
            st["sampled"][w.index] = w.sampled()
        st["left"] -= 1
        if st["left"] == 0:
            finish_shard(w.shard)

    max_inflight = args.max_inflight or args.max_num_seqs + 512
    totals = stream(llm.llm_engine, works(), params_for, max_inflight, on_finish, status_s=60 * args.status_minutes)
    print("stream ended: " + ", ".join(f"{k} {v:,}" for k, v in sorted(totals.items())), flush=True)


def run_batch(args, llm, tok, rows, todo, own, ends, stop_starting, write_raw, SamplingParams) -> None:
    """The old engine: one vLLM call per shard, n samples per problem."""
    sp = SamplingParams(n=args.n, temperature=args.temperature, top_p=args.top_p,
                        max_tokens=args.max_new_tokens or None, stop_token_ids=ends or None)
    for s in todo:
        if stop_starting():
            break
        shard = rows[s * args.shard_size:(s + 1) * args.shard_size]
        prompts = build_prompts(tok, args.teacher, [r["problem"] for r in shard])
        room = args.max_model_len - (args.max_new_tokens or 16)     # vLLM rejects a whole batch if one prompt is too long
        fits = [len(ids) <= room for ids in tok(prompts, add_special_tokens=False)["input_ids"]]
        n_long = fits.count(False)
        shard = [r for r, ok in zip(shard, fits) if ok]
        t = time.time()
        outs = llm.generate([p for p, ok in zip(prompts, fits) if ok], sp, use_tqdm=False)
        dt = time.time() - t
        n_new = 0
        extra = {"generate_s": round(dt, 1), "skipped_long_prompts": n_long}
        if own:
            samples = [c for o in outs for c in o.outputs]
            extra["same_tokens"] = round(same_tokens(tok, [c.text.strip() for c in samples],
                                                     [list(c.token_ids) for c in samples], ends) / max(1, len(samples)), 4)
        out_rows = []
        for r, o in zip(shard, outs):
            for k, c in enumerate(o.outputs):
                n_new += len(c.token_ids)
                out_rows.append({**{key: v for key, v in r.items() if key not in GENERATED}, "sample": k,
                                 "solution": c.text.strip(), "new_tokens": len(c.token_ids), "finish": c.finish_reason})
        write_raw(s, out_rows, extra)
        print(f"shard {s}: {len(shard):,} problems x {args.n}, {n_new:,} new tokens in {dt:.0f} s "
              f"({n_new / dt:,.0f} tokens/s)" + (f"; {n_long} prompts too long, skipped" if n_long else "")
              + (f"; {extra['same_tokens']:.1%} of samples keep their tokens when tokenized again" if own else ""),
              flush=True)


if __name__ == "__main__":
    main()
