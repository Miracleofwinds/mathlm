"""Generate teacher solutions for SFT / off-policy distillation, with rejection sampling.

Uses the teacher's own chat template (thinking disabled for Qwen3 / Qwen3.5+, so solutions stay short),
then verifies the final answer against the gold label and keeps only correct ones by default.
Run once per teacher: the SFT arm of the research grid must be trained on data written by the
same teacher that later does OPD, or the comparison is confounded.

    python -m mathlm.data.gen_teacher_solutions --teacher Qwen/Qwen3.5-4B --dataset gsm8k --split train \
        --n 1 --temperature 0.7 --max-new-tokens 1024 --out data/sft/qwen35_4b_gsm8k_train.jsonl
    python -m mathlm.data.gen_teacher_solutions --teacher Qwen/Qwen3.5-4B --dataset math --split train \
        --backend vllm --out data/sft/qwen35_4b_math_train.jsonl
"""
from __future__ import annotations

import argparse
import os
import re
import time

import torch

from ..chat import MATH_INSTRUCTION, end_token_ids
from ..train.common import pick_device
from .problem_sets import extract_prediction, is_correct, load_problems, read_jsonl, write_jsonl

_THINK = re.compile(r"<think>.*?</think>\s*", flags=re.DOTALL)


def build_chat_prompts(tok, problems: list[str]) -> list[str]:
    out = []
    for p in problems:
        msgs = [{"role": "user", "content": f"{p.strip()}\n{MATH_INSTRUCTION}"}]
        try:
            s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        out.append(s)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--dataset", default="gsm8k", help="gsm8k | math | path/to/problems.jsonl")
    ap.add_argument("--split", default="train")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--n", type=int, default=1, help="samples per problem")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--backend", default="hf", choices=["hf", "vllm"])
    ap.add_argument("--keep", default="correct", choices=["correct", "all"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = read_jsonl(args.dataset) if args.dataset.endswith(".jsonl") else load_problems(args.dataset, args.split)
    rows = rows[: args.limit or None]
    print(f"{len(rows)} problems x {args.n} samples from {args.teacher}")

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.teacher)
    prompts = build_chat_prompts(tok, [r["problem"] for r in rows])
    t0 = time.time()

    if args.backend == "vllm":
        from vllm import LLM, SamplingParams

        llm = LLM(model=args.teacher, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.85)
        sp = SamplingParams(n=args.n, temperature=args.temperature, top_p=args.top_p, max_tokens=args.max_new_tokens)
        gens = [[o.text for o in res.outputs] for res in llm.generate(prompts, sp)]
    else:
        from transformers import AutoModelForCausalLM

        device = pick_device("auto")                         # CUDA, else MPS on a Mac, else the CPU
        dtype = torch.float32 if device == "cpu" else torch.bfloat16
        tok.padding_side = "left"
        model = AutoModelForCausalLM.from_pretrained(args.teacher, dtype=dtype).to(device).eval()
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        gens = [[] for _ in prompts]
        for i in range(0, len(prompts), args.batch_size):
            enc = tok(prompts[i:i + args.batch_size], return_tensors="pt", padding=True).to(device)
            with torch.no_grad():
                out = model.generate(**enc, do_sample=args.temperature > 0, temperature=max(args.temperature, 1e-5),
                                     top_p=args.top_p, max_new_tokens=args.max_new_tokens, num_return_sequences=args.n,
                                     eos_token_id=end_token_ids(tok), pad_token_id=pad_id)   # <|im_end|> ends a turn
            texts = tok.batch_decode(out[:, enc["input_ids"].size(1):], skip_special_tokens=True)
            for j, t in enumerate(texts):
                gens[i + j // args.n].append(t)
            print(f"  {min(i + args.batch_size, len(prompts))}/{len(prompts)}  {time.time()-t0:.0f}s", flush=True)

    out_rows, n_correct = [], 0
    for r, samples in zip(rows, gens):
        for s in samples:
            s = _THINK.sub("", s).strip()
            ok = is_correct(extract_prediction(s), r["answer"])
            n_correct += ok
            if args.keep == "all" or ok:
                out_rows.append({"problem": r["problem"], "solution": s, "answer": r["answer"], "correct": ok,
                                 "teacher": args.teacher, "source": r.get("source", args.dataset)})
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    write_jsonl(args.out, out_rows)
    total = len(rows) * args.n
    print(f"teacher accuracy {n_correct/max(1,total):.1%}; wrote {len(out_rows)} rows -> {args.out}")


if __name__ == "__main__":
    main()
