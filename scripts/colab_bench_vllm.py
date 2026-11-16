"""Measure a Qwen3.5 teacher's generation speed and accuracy in vLLM on a Colab G4 (RTX PRO 6000, 96 GB), before it writes a corpus.

Run on the Mac from the repo root. `colab run` rents a fresh VM, runs this file there and releases the VM afterwards, also on error.
An argument with a slash in it is the model (default Qwen/Qwen3.5-4B); the others name configurations:
    colab run --gpu G4 --timeout 7200 scripts/colab_bench_vllm.py                             # the 4B, bf16_s16 and fp8_s16
    colab run --gpu G4 --timeout 7200 scripts/colab_bench_vllm.py bf16_s16 fp8_s16 bf16_s32    # plus vLLM's default
    caffeinate -is colab run --gpu G4 --timeout 10800 scripts/colab_bench_vllm.py Qwen/Qwen3.5-9B fp8_s16 max_new=none 2>&1 \\
        | sed -l -E 's/\\?[^ ]*//g' | tee results/bench_qwen35_9b.log                         # the 9B in fp8; the log stays here
(sed -l: line by line on macOS; a plain sed in a pipe holds the output back in 4 KB blocks, and vLLM prints little while it
generates, so the terminal can sit on a half line for a long time.)

max_new=none sets no limit on new tokens: an answer ends at its end-of-turn token. The model's context is still bounded, at
CONTEXT tokens (vLLM needs a length), which only an output that never stops reaches, so outputs there are counted as runaways.
The summary gives the length distribution (median, 90th and 99th percentile, longest, the share past 1,024 to 8,192 tokens)
and grades the same outputs once more as if cut at 1,024, the 4B's setting, to compare with its numbers below. max_new=N sets a
limit of N instead (default 1,024). The 4B's corpus, written at 1,024, lost 49% of its samples and 64% of its generated tokens to
that limit, and 42% of its problems had every sample cut (2026-11-11); its cut samples were long, not looping.

The 4B (2026-11-09), fp8_s16 against bf16_s16: 14,973 against 9,889 tokens/s, 592 and 591 new tokens on average, 22.4% and
21.9% cut at 1,024, accuracy 75.8% and 76.1% (GSM8K 92.2% and 92.3%, MATH 59.3% and 59.9%), McNemar p 0.35 between the two;
bf16_s32 (vLLM's default) 7,453 tokens/s at the same accuracy. So the corpus was written in fp8_s16.

Configurations, as weights / KV cache / linear-attention state:
    bf16_s32   bf16 / bf16 / fp32    vLLM's default for this model, whose config asks for an fp32 state
    bf16_s16   bf16 / bf16 / bf16
    fp8_s16    fp8 / fp8 / bf16      vLLM's online fp8 (W8A8); if it fails, fp8w_s16 (fp8 / bf16 / bf16) runs instead

Every configuration answers the same 6,000 training problems (3,000 GSM8K, 3,000 MATH; never a test set) in the form
gen_teacher_solutions.py uses: the model's own chat template, thinking off, our \\boxed{} instruction. Decoding is greedy, with at
most 1,024 new tokens and up to 1,024 sequences at once. Each configuration runs in its own process, so its GPU memory is freed
before the next. The script prints output tokens per second (prefill included), mean length, the share cut off at 1,024 tokens and
accuracy (graded as mathlm/data/problem_sets.py does), then compares the configurations on the same problems. The VM is released at
the end, so everything worth keeping is in the printed log, including a final BENCH_SUMMARY json line. Rough cost: the 4B's two
default configurations took about 30 min and 5 units. The 9B has 1.9 times the 4B's compute per token; in fp8 alone with no limit
it should take about 30 to 50 min and 5 to 8 units, most of it installing vLLM, downloading and loading the model, and the
generation, whose length is what this run measures (not measured; a few runaways to the context add a few minutes at the end).
Generation runs in fp8 from here on (the 4B lost nothing by it); the teacher's distributions for distillation stay in bf16.
"""
import json
import math
import os
import re
import shlex
import subprocess
import sys

MODEL = "Qwen/Qwen3.5-4B"   # the default; an argument with a slash in it replaces it
PER_SET = 3000            # GSM8K-train and MATH-train problems each
MAX_NEW = 1024            # the default limit on new tokens; max_new=none lifts it (0 below)
CONTEXT = 32768           # the model's context with no limit: a bound only an output that never stops reaches
UNITS_PER_HOUR = 9        # the user's G4 rate, 2026-11-09
WORK = os.environ.get("BENCH_DIR", "/content/bench")
COMMON = {"dtype": "bfloat16", "max_model_len": 2048, "gpu_memory_utilization": 0.90, "max_num_seqs": 1024,
          "limit_mm_per_prompt": {"image": 0, "video": 0}, "seed": 0}
CONFIGS = {   # weights / KV cache / linear-attention state
    "bf16_s32": {},
    "bf16_s16": {"mamba_ssm_cache_dtype": "bfloat16"},
    "fp8_s16": {"quantization": "fp8", "kv_cache_dtype": "fp8", "mamba_ssm_cache_dtype": "bfloat16"},
    "fp8w_s16": {"quantization": "fp8", "mamba_ssm_cache_dtype": "bfloat16"},
}
FALLBACK = {"fp8_s16": "fp8w_s16"}     # if the fp8 KV cache does not run on this card, keep the fp8 weights alone
DEFAULT = ["bf16_s16", "fp8_s16"]

VERSIONS = r'''
import torch, vllm
cap = torch.cuda.get_device_capability(0)
print("gpu", torch.cuda.get_device_name(0), "capability", cap)
print("torch", torch.__version__, "cuda", torch.version.cuda, "vllm", vllm.__version__)
ok = f"sm_{cap[0]}{cap[1]}" in torch.cuda.get_arch_list()
print("torch built for this card:", ok)
raise SystemExit(0 if ok else 1)
'''

LIB = r'''
"""Helpers for colab_bench_vllm.py, written to the VM and run as separate processes: prep, gen and grade."""
import json, random, re, sys, time

MATH_INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."    # mathlm/chat.py
MATH_SUBJECTS = ("algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra",
                 "precalculus")
_NUM_RE = re.compile(r"-?\d[\d,]*\.?\d*")


# last_boxed, extract_prediction and is_correct are copies of mathlm/data/problem_sets.py, since the VM has only this file.
def last_boxed(text):
    idx = text.rfind("\\boxed")
    if idx < 0:
        return None
    i = text.find("{", idx)
    if i < 0:
        return None
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1:j].strip()
    return None


def extract_prediction(text):
    b = last_boxed(text)
    if b is not None:
        return b
    m = re.findall(r"answer is[:\s]*\$?([^\n$]+?)\$?(?:\.|\n|$)", text, flags=re.IGNORECASE)
    if m:
        return m[-1].strip().rstrip(".")
    nums = _NUM_RE.findall(text)
    return nums[-1].replace(",", "") if nums else None


def is_correct(prediction, gold):
    if prediction is None:
        return False
    try:
        from math_verify import parse, verify
        g = parse("\\boxed{" + gold + "}")
        p = parse("\\boxed{" + prediction + "}")
        if g and p and verify(g, p):
            return True
    except Exception:
        pass
    try:
        return abs(float(prediction.replace(",", "")) - float(gold.replace(",", ""))) < 1e-6
    except ValueError:
        return prediction.strip() == gold.strip()


def prep(model, per_set, out):
    from datasets import load_dataset
    from transformers import AutoTokenizer
    gsm = [{"problem": r["question"], "answer": r["answer"].split("####")[-1].strip().replace(",", ""), "source": "gsm8k"}
           for r in load_dataset("openai/gsm8k", "main", split="train")]
    mth = []
    for subj in MATH_SUBJECTS:
        for r in load_dataset("EleutherAI/hendrycks_math", subj, split="train"):
            ans = last_boxed(r["solution"])
            if ans is not None:
                mth.append({"problem": r["problem"], "answer": ans, "source": "math"})
    rng = random.Random(0)
    rows = rng.sample(gsm, per_set) + rng.sample(mth, per_set)
    tok = AutoTokenizer.from_pretrained(model)
    with open(out, "w") as f:
        for r in rows:
            msgs = [{"role": "user", "content": r["problem"].strip() + "\n" + MATH_INSTRUCTION}]
            r["prompt"] = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            f.write(json.dumps(r) + "\n")
    print(f"{len(rows)} problems ({per_set} GSM8K, {per_set} MATH, training splits) -> {out}")


def gen(name, kw, problems, out, max_new):
    from vllm import LLM, SamplingParams
    prompts = [json.loads(line)["prompt"] for line in open(problems)]
    t = time.time()
    llm = LLM(**kw)
    load_s = time.time() - t
    try:
        cc = llm.llm_engine.vllm_config.cache_config
        print(f"[{name}] kv cache {cc.cache_dtype}, mamba cache {cc.mamba_cache_dtype}, ssm state {cc.mamba_ssm_cache_dtype}",
              flush=True)
    except Exception as e:
        print(f"[{name}] cache settings not readable: {e!r}", flush=True)
    llm.generate(prompts[:64], SamplingParams(temperature=0, max_tokens=32), use_tqdm=False)       # warm-up
    t = time.time()
    outs = llm.generate(prompts, SamplingParams(temperature=0, max_tokens=max_new or None), use_tqdm=False)   # 0: no limit
    gen_s = time.time() - t
    with open(out, "w") as f:
        for o in outs:
            c = o.outputs[0]
            f.write(json.dumps({"text": c.text, "n": len(c.token_ids), "finish": c.finish_reason,
                                "prompt_n": len(o.prompt_token_ids), "ids": list(c.token_ids)}) + "\n")
    with open(out + ".timing", "w") as f:
        json.dump({"load_s": load_s, "gen_s": gen_s}, f)
    n = sum(len(o.outputs[0].token_ids) for o in outs)
    print(f"[{name}] loaded in {load_s:.0f} s; {n:,} new tokens in {gen_s:.0f} s, {n / gen_s:,.0f} tokens/s", flush=True)


def grade(problems, out, model, caps):
    """Grade every output, and again as if generation had stopped at each token cap: the output cut to its first CAP tokens
    (cap 0: the whole output). Greedy decoding writes the same tokens whatever the cap, so one run answers every cap."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model)
    rows = [json.loads(line) for line in open(problems)]
    gens = [json.loads(line) for line in open(out)]
    for r, g in zip(rows, gens):
        g["correct"] = is_correct(extract_prediction(g["text"]), r["answer"])
        g["source"] = r["source"]
        ids = g.pop("ids")
        g["caps"] = {}
        for cap in caps:
            if cap == 0 or len(ids) <= cap:  # done within this cap (or no cap): as it is
                g["caps"][str(cap)] = [g["correct"], g["finish"] != "length"]
            else:                            # cut at this cap: graded on what it had written by then
                text = tok.decode(ids[:cap], skip_special_tokens=True)
                g["caps"][str(cap)] = [is_correct(extract_prediction(text), r["answer"]), False]
    with open(out, "w") as f:
        for g in gens:
            f.write(json.dumps(g) + "\n")
    print(f"graded {len(gens)}: accuracy {sum(g['correct'] for g in gens) / len(gens):.1%}", flush=True)


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "prep":
        prep(args[0], int(args[1]), args[2])
    elif cmd == "gen":
        gen(args[0], json.loads(args[1]), args[2], args[3], int(args[4]))
    elif cmd == "grade":
        grade(args[0], args[1], args[2], [int(c) for c in args[3].split(",")])
    else:
        raise SystemExit(f"unknown command {cmd}")
'''


def sh(cmd: str) -> tuple[int, list[str]]:
    """Run a shell command, printing its output line by line (the kernel does not show a child's output by itself)."""
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines = []
    for line in p.stdout:
        print(line, end="", flush=True)
        lines.append(line)
    return p.wait(), lines


def mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value from the two discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def share(flags) -> float:
    flags = list(flags)
    return sum(flags) / max(1, len(flags))


def cap_table(gens: list[dict], caps: list[int]) -> dict[str, dict]:
    """For each token cap, what generation stopped there would have given: accuracy as an eval grades it (a boxed answer
    written before the cut counts), the share cut, the share usable for a corpus (done and correct), the tokens it would
    have cost and the tokens per usable solution, and the usable solutions' mean length."""
    out = {}
    for cap in caps:
        at = [g["caps"][str(cap)] for g in gens]
        usable = [g for g, (ok, done) in zip(gens, at) if ok and done]
        cost = sum(min(g["n"], cap) if cap else g["n"] for g in gens)
        out[str(cap) if cap else "none"] = {
                         "accuracy": round(share(ok for ok, _ in at), 4), "cut": round(share(not d for _, d in at), 4),
                         "usable": round(len(usable) / len(gens), 4), "tokens": cost,
                         "tokens_per_usable": round(cost / max(1, len(usable))),
                         "usable_mean_len": round(sum(g["n"] for g in usable) / max(1, len(usable)))}
    return out


def summarize(model: str, names: list[str], logs: dict[str, str], caps: list[int]) -> None:
    if not names:
        print("\n===== no configuration finished", flush=True)
        return
    rows, correct, texts, by_cap = {}, {}, {}, {}
    for name in names:
        gens = [json.loads(line) for line in open(f"{WORK}/{name}.jsonl")]
        t = json.load(open(f"{WORK}/{name}.jsonl.timing"))
        n_out = sum(g["n"] for g in gens)
        conc = re.findall(r"Maximum concurrency for [\d,]+ tokens per request: ([\d,.]+)x", logs.get(name, ""))
        hours = 1e9 / (n_out / t["gen_s"]) / 3600
        rows[name] = {"tokens_per_s": round(n_out / t["gen_s"]), "mean_new_tokens": round(n_out / len(gens), 1),
                      "cut_at_limit": round(share(g["finish"] == "length" for g in gens), 4),
                      "accuracy": round(share(g["correct"] for g in gens), 4),
                      "gsm8k": round(share(g["correct"] for g in gens if g["source"] == "gsm8k"), 4),
                      "math": round(share(g["correct"] for g in gens if g["source"] == "math"), 4),
                      "max_concurrency": float(conc[-1].replace(",", "")) if conc else None,
                      "load_s": round(t["load_s"]), "generate_s": round(t["gen_s"]),
                      "hours_per_1b_tokens": round(hours, 1), "units_per_1b_tokens": round(hours * UNITS_PER_HOUR)}
        correct[name] = [g["correct"] for g in gens]
        texts[name] = [g["text"] for g in gens]
        by_cap[name] = cap_table(gens, caps)
        lens = sorted(g["n"] for g in gens)
        q = lambda p: lens[min(len(lens) - 1, int(p * len(lens)))]
        rows[name]["lengths"] = {"p50": q(0.5), "p90": q(0.9), "p99": q(0.99), "max": lens[-1],
                                 **{f"over_{c}": round(share(x > c for x in lens), 4) for c in (1024, 2048, 4096, 8192)}}
    limit = f"up to {caps[-1]:,} new tokens" if caps[-1] else f"no limit on new tokens (context {CONTEXT:,})"
    print(f"\n===== summary: {model}, {len(correct[names[0]]):,} training problems, greedy, {limit}", flush=True)
    print(f"{'config':10} {'tokens/s':>9} {'mean len':>8} {'cut':>6} {'acc':>6} {'GSM8K':>6} {'MATH':>6} {'max conc':>9} "
          f"{'load':>6} {'gen':>6}  1B tokens at this rate")
    for name, r in rows.items():
        conc = f"{r['max_concurrency']:,.0f}x" if r["max_concurrency"] else "?"
        print(f"{name:10} {r['tokens_per_s']:>9,} {r['mean_new_tokens']:>8.0f} {r['cut_at_limit']:>6.1%} {r['accuracy']:>6.1%} "
              f"{r['gsm8k']:>6.1%} {r['math']:>6.1%} {conc:>9} {r['load_s']:>5}s {r['generate_s']:>5}s  "
              f"{r['hours_per_1b_tokens']} h, about {r['units_per_1b_tokens']} units")
    pairs = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            a_only = sum(x and not y for x, y in zip(correct[a], correct[b]))
            b_only = sum(y and not x for x, y in zip(correct[a], correct[b]))
            same = share(x == y for x, y in zip(texts[a], texts[b]))
            p = mcnemar_p(a_only, b_only)
            print(f"{a} vs {b}: same text {same:.1%}; only {a} right {a_only}, only {b} right {b_only} (McNemar p {p:.3f})")
            pairs.append({"a": a, "b": b, "same_text": round(same, 4), "a_only": a_only, "b_only": b_only, "p": round(p, 4)})
    print("\nnew tokens per output: median, 90th and 99th percentile, longest; share longer than 1,024 / 2,048 / 4,096 / 8,192")
    for name, r in rows.items():
        L = r["lengths"]
        print(f"{name:10} {L['p50']:>6,} {L['p90']:>6,} {L['p99']:>6,} {L['max']:>7,}   " +
              " / ".join(f"{L[f'over_{c}']:.1%}" for c in (1024, 2048, 4096, 8192)))
        if not caps[-1]:
            print(f"{name:10} {r['cut_at_limit']:.2%} ran to the {CONTEXT:,}-token context without ending (runaways)")
    if len(caps) > 1:
        print("\nthe same outputs graded as they are and as if cut at 1,024 (the 4B's setting): accuracy as an eval grades it; "
              "cut; usable for a corpus (done and correct); tokens per usable solution; usable solutions' mean length")
        for name in names:
            for cap, c in by_cap[name].items():
                print(f"{name:10} {cap:>6}  acc {c['accuracy']:>6.1%}  cut {c['cut']:>6.1%}  usable {c['usable']:>6.1%}  "
                      f"{c['tokens_per_usable']:>6,} tokens per usable  usable mean {c['usable_mean_len']:>5,}")
    print("BENCH_SUMMARY " + json.dumps({"model": model, "configs": rows, "by_cap": by_cap, "pairs": pairs}), flush=True)


def parse_args(argv: list[str]) -> tuple[str, list[str], int]:
    """(model, configurations, limit on new tokens) from the arguments: one with a slash in it is the model, max_new=N or
    max_new=none the limit (default MAX_NEW; none gives 0, no limit), the rest name configurations."""
    is_limit = lambda a: re.fullmatch(r"max_new=(\d+|none)", a)
    models = [a for a in argv if "/" in a]
    limits = [a.split("=", 1)[1] for a in argv if is_limit(a)]
    unknown = [a for a in argv if "/" not in a and a not in CONFIGS and not is_limit(a)]
    if len(models) > 1 or len(limits) > 1 or unknown or (limits and limits[0] != "none" and int(limits[0]) < 256):
        raise SystemExit(f"usage: colab_bench_vllm.py [MODEL] [max_new=N|none] [{' '.join(CONFIGS)}]; got {' '.join(argv)}")
    max_new = MAX_NEW if not limits else 0 if limits[0] == "none" else int(limits[0])
    return (models[0] if models else MODEL), (list(dict.fromkeys(a for a in argv if a in CONFIGS)) or DEFAULT), max_new


def main() -> None:
    model, names, max_new = parse_args(sys.argv[1:])
    caps = ([1024] if not max_new or max_new > 1024 else []) + [max_new]      # graded as they are and as if cut at 1,024
    COMMON["max_model_len"] = CONTEXT if not max_new else max(COMMON["max_model_len"], max_new + 1024)
    print("model:", model, "· configurations:", ", ".join(names), "· new tokens:", max_new or "no limit", flush=True)
    os.makedirs(WORK, exist_ok=True)
    lib = f"{WORK}/lib.py"
    with open(lib, "w") as f:
        f.write(LIB)
    py = shlex.quote(sys.executable)
    problems = f"{WORK}/problems.jsonl"
    steps = [
        ("GPU and disk", "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv && df -h /"),
        ("install vLLM and math-verify",
         f"(command -v uv >/dev/null && uv pip install --system -q -U vllm math-verify) || {py} -m pip install -q -U vllm math-verify"),
        ("versions", f"{py} -c {shlex.quote(VERSIONS)}"),
        ("problems", f"{py} {lib} prep {shlex.quote(model)} {PER_SET} {problems}"),
    ]
    for title, cmd in steps:
        print(f"\n===== {title}", flush=True)
        code, _ = sh(cmd)
        if code:
            print(f"===== {title}: failed with exit code {code}", flush=True)
            sys.exit(code)
    logs, done, queue = {}, [], list(names)
    while queue:
        name = queue.pop(0)
        print(f"\n===== {name}: {json.dumps(CONFIGS[name])}", flush=True)
        out = f"{WORK}/{name}.jsonl"
        kw = {**COMMON, "model": model, **CONFIGS[name]}
        code, lines = sh(f"{py} {lib} gen {name} {shlex.quote(json.dumps(kw))} {problems} {out} {max_new}")
        logs[name] = "".join(lines)
        if code == 0:
            code, _ = sh(f"{py} {lib} grade {problems} {out} {shlex.quote(model)} {','.join(map(str, caps))}")
        if code == 0:
            done.append(name)
            continue
        print(f"===== {name}: failed with exit code {code}", flush=True)
        if FALLBACK.get(name) and FALLBACK[name] not in names:
            print(f"===== trying {FALLBACK[name]} instead", flush=True)
            queue.insert(0, FALLBACK[name])
    summarize(model, done, logs, caps)
    sys.exit(0 if done else 1)


if __name__ == "__main__":
    main()
