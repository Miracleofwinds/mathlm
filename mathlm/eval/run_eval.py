"""Evaluate an HF checkpoint on GSM8K / MATH-500 or on problem files, plus held-out NLL of teacher solutions.

    # chat (post-SFT / post-OPD) models: zero-shot, boxed answer
    python -m mathlm.eval.run_eval --model out/opd_100m --tasks gsm8k math500 --mode chat --out results/opd_100m
    # base (pretrain / midtrain) models: 4-shot
    python -m mathlm.eval.run_eval --model out/midtrain_100m/hf --tasks gsm8k --mode base --shots 4
    # continuous metric for tiny students whose accuracy is ~0: NLL of teacher-written solutions
    python -m mathlm.eval.run_eval --model out/midtrain_100m/hf --nll data/sft/val.jsonl
    # other problems with an answer, one task per file, named after it: the pool's held-out dev split
    python -m mathlm.eval.run_eval --model out/midtrain2_545m/hf --problems data/pool/dev.jsonl --max-new-tokens 1536
    # in vLLM (on a GPU; the students need scripts/patch_vllm_gdn.py first), as scripts/colab_eval_start.py runs it
    python -m mathlm.eval.run_eval --model out/midtrain3_545m/hf --tasks gsm8k math500 --problems data/pool/dev.jsonl \\
        --backend vllm --max-new-tokens 3584 --max-model-len 4096
    # quick smoke: --limit 20

Every run appends one line per task to results/summary.jsonl, which is the table in the report. Rows that carry a rel_tol
(WebInstruct's) are graded with it. In vLLM every record also has its token counts and why it ended, and the summary the
mean new tokens and the share cut at the limit.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import torch

from ..chat import MATH_INSTRUCTION, end_token_ids, format_example, format_prompt
from ..data.problem_sets import extract_prediction, is_correct, load_problems, read_jsonl
from ..losses import chunked_cross_entropy
from ..train.common import autocast_ctx, pick_device, pick_dtype

BASE_STOPS = ["\n\nQuestion:", "\n\nProblem:", "\n\n\n"]


# --------------------------------------------------------------------------- prompts
def gsm8k_demo(r: dict) -> str:
    body = r["solution"].split("####")[0].strip()
    return f"Question: {r['problem'].strip()}\nAnswer: {body} The answer is {r['answer']}.\n\n"


def math_demo(r: dict) -> str:
    return f"Problem:\n{r['problem'].strip()}\nSolution:\n{r['solution'].strip()}\n\n"


def build_prompts(task: str, rows: list[dict], mode: str, shots: int) -> list[str]:
    if mode == "chat":
        return [format_prompt(r["problem"], MATH_INSTRUCTION) for r in rows]
    if task == "gsm8k":
        demos = "".join(gsm8k_demo(d) for d in load_problems("gsm8k", "train", shots))
        return [demos + f"Question: {r['problem'].strip()}\nAnswer:" for r in rows]
    demos = "".join(math_demo(d) for d in load_problems("math", "train", shots))
    return [demos + f"Problem:\n{r['problem'].strip()}\nSolution:\n" for r in rows]


# --------------------------------------------------------------------------- generation backends
class HFGenerator:
    def __init__(self, path: str, device: str, max_model_len: int):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(path)
        self.tok.padding_side = "left"
        self.device = device
        self.dtype = pick_dtype("auto", device)
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=self.dtype).to(device).eval()
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        self.max_model_len = max_model_len

    @torch.no_grad()
    def generate(self, prompts: list[str], max_new_tokens: int, stops: list[str], batch_size: int) -> list[str]:
        outs = []
        for i in range(0, len(prompts), batch_size):
            batch = prompts[i:i + batch_size]
            enc = self.tok(batch, return_tensors="pt", padding=True, truncation=True,
                           max_length=self.max_model_len - max_new_tokens).to(self.device)
            kw = dict(stop_strings=stops, tokenizer=self.tok) if stops else {}
            gen = self.model.generate(**enc, do_sample=False, max_new_tokens=max_new_tokens,
                                      eos_token_id=end_token_ids(self.tok), pad_token_id=self.pad_id, **kw)
            texts = self.tok.batch_decode(gen[:, enc["input_ids"].size(1):], skip_special_tokens=True)
            outs += [truncate_at(t, stops) for t in texts]
            print(f"  generated {min(i + batch_size, len(prompts))}/{len(prompts)}", flush=True)
        return outs

    @torch.no_grad()
    def nll(self, rows: list[dict], batch_size: int, max_len: int) -> tuple[float, int]:
        self.tok.padding_side = "right"
        loss_sum, n_sum = 0.0, 0
        for i in range(0, len(rows), batch_size):
            exs = []
            for r in rows[i:i + batch_size]:
                p, c = format_example(r["problem"], r["solution"], MATH_INSTRUCTION)
                p_ids = self.tok.encode(p, add_special_tokens=False)
                c_ids = self.tok.encode(c, add_special_tokens=False)
                exs.append(((p_ids + c_ids)[:max_len], ([-100] * len(p_ids) + c_ids)[:max_len]))
            L = max(len(x) for x, _ in exs)
            ids = torch.full((len(exs), L), self.pad_id, dtype=torch.long)
            labels = torch.full((len(exs), L), -100, dtype=torch.long)
            mask = torch.zeros((len(exs), L), dtype=torch.long)
            for j, (x, y) in enumerate(exs):
                ids[j, :len(x)], labels[j, :len(y)], mask[j, :len(x)] = torch.tensor(x), torch.tensor(y), 1
            ids, labels, mask = ids.to(self.device), labels.to(self.device), mask.to(self.device)
            with autocast_ctx(self.device, self.dtype):
                h = self.model.model(input_ids=ids, attention_mask=mask).last_hidden_state
                ls, n = chunked_cross_entropy(h[:, :-1].reshape(-1, h.size(-1)), self.model.lm_head.weight,
                                              labels[:, 1:].reshape(-1))
            loss_sum += float(ls)
            n_sum += int(n)
        return loss_sum / max(1, n_sum), n_sum


class VLLMGenerator:
    def __init__(self, path: str, max_model_len: int, gpu_mem: float = 0.6):
        from transformers import AutoTokenizer
        from vllm import LLM

        self.llm = LLM(model=path, dtype="bfloat16", max_model_len=max_model_len, gpu_memory_utilization=gpu_mem)
        self.tok = AutoTokenizer.from_pretrained(path)
        self.ends = end_token_ids(self.tok)      # as HFGenerator: <|im_end|> ends a chat turn
        self.max_model_len = max_model_len
        self.meta: list[dict] = []

    def generate(self, prompts, max_new_tokens, stops, batch_size):
        """Greedy answers to all the prompts in one call: vLLM batches them itself, so batch_size is not used. A prompt
        that leaves less than max_new_tokens of the context gets what is left, so no request asks for more than the model
        holds. self.meta then has, for each answer, its prompt's tokens, its new tokens and why it ended: "stop" (an end
        token or stop string) or "length" (its budget ran out)."""
        from vllm import SamplingParams

        ids = [self.tok(p).input_ids for p in prompts]          # tokenized as vLLM would tokenize the text
        full = [i for i, x in enumerate(ids) if len(x) >= self.max_model_len]
        if full:
            raise SystemExit(f"{len(full)} prompts fill the whole {self.max_model_len}-token context (the first is "
                             f"number {full[0]}): raise --max-model-len")
        params = [SamplingParams(temperature=0.0, max_tokens=min(max_new_tokens, self.max_model_len - len(x)),
                                 stop=stops or None, stop_token_ids=self.ends) for x in ids]
        outs = self.llm.generate([{"prompt_token_ids": x} for x in ids], params)
        self.meta = [{"prompt_tokens": len(x), "new_tokens": len(o.outputs[0].token_ids), "finish": o.outputs[0].finish_reason}
                     for x, o in zip(ids, outs)]
        return [truncate_at(o.outputs[0].text, stops) for o in outs]


def problem_solution(row: dict) -> dict | None:
    """A row for --nll: {problem, solution} as it is, or a chat row with one user and one assistant message, as in the release's
    sft/val.jsonl. Chat rows with a system prompt or several turns give None, since format_example writes a single turn."""
    if "messages" not in row:
        return row
    msgs = row["messages"]
    if [m["role"] for m in msgs] != ["user", "assistant"]:
        return None
    return {"problem": msgs[0]["content"], "solution": msgs[1]["content"]}


def load_tasks(tasks: list[str], files: list[str], limit: int | None) -> list[tuple[str, list[dict]]]:
    """(name, rows) for each test set and for each jsonl file of {problem, answer} rows, which is named after the file."""
    sets = [(t, load_problems(t, "test", limit)) for t in tasks]
    for path in files:
        sets.append((os.path.splitext(os.path.basename(path))[0], read_jsonl(path)[:limit]))
    return sets


def by_source(records: list[dict]) -> dict[str, dict]:
    """Accuracy per source, for a set that mixes several (the pool); empty when the rows have one source or none."""
    groups: dict[str, list[bool]] = {}
    for r in records:
        if r.get("source"):
            groups.setdefault(r["source"], []).append(r["correct"])
    if len(groups) < 2:
        return {}
    return {s: {"n": len(c), "accuracy": sum(c) / len(c)} for s, c in sorted(groups.items())}


def make_records(rows: list[dict], outputs: list[str], meta: list[dict] | None = None) -> list[dict]:
    """One graded record per row. A row's own rel_tol (WebInstruct's answers, which are rounded) lets the answer be off by
    that share, as when the corpus was graded (gen_corpus); rows without one are graded exactly. meta, when the generator
    gives it, adds each answer's token counts and why it ended."""
    records = []
    for i, (r, o) in enumerate(zip(rows, outputs)):
        pred = extract_prediction(o)
        records.append({**{k: r[k] for k in ("id", "source") if k in r}, "problem": r["problem"], "gold": r["answer"],
                        "pred": pred, "correct": is_correct(pred, r["answer"], float(r.get("rel_tol", 0.0))),
                        **(meta[i] if meta else {}), "output": o})
    return records


def length_summary(records: list[dict]) -> dict:
    """Mean new tokens and the share of answers that ran out of their budget, when the records carry them."""
    if not records or "finish" not in records[0]:
        return {}
    n = len(records)
    return {"mean_new_tokens": sum(r["new_tokens"] for r in records) / n,
            "cut_at_limit": sum(r["finish"] == "length" for r in records) / n}


def truncate_at(text: str, stops: list[str]) -> str:
    for s in stops or []:
        k = text.find(s)
        if k >= 0:
            text = text[:k]
    return text


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tasks", nargs="*", default=[], choices=["gsm8k", "math500"])
    ap.add_argument("--problems", nargs="*", default=[],
                    help="jsonl files of {problem, answer} rows, each a task named after the file; in base mode they get the MATH examples")
    ap.add_argument("--mode", default="chat", choices=["chat", "base"])
    ap.add_argument("--shots", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--backend", default="hf", choices=["hf", "vllm"])
    ap.add_argument("--nll", default="", help="jsonl of {problem, solution} or single-turn {messages}: report per-token NLL of the solutions")
    ap.add_argument("--out", default="")
    ap.add_argument("--tag", default="")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    tag = args.tag or os.path.basename(os.path.normpath(args.model))
    out_dir = args.out or os.path.join("results", tag)
    os.makedirs(out_dir, exist_ok=True)
    # vLLM forks its engine process. A parent that has asked torch about CUDA, even torch.cuda.is_available(), leaves that
    # child unable to initialize it, so the device is picked for the transformers backend only.
    if args.backend == "vllm":
        gen = VLLMGenerator(args.model, args.max_model_len)
    else:
        gen = HFGenerator(args.model, pick_device(args.device), args.max_model_len)

    for task, rows in load_tasks(args.tasks, args.problems, args.limit or None):
        prompts = build_prompts(task, rows, args.mode, args.shots)
        stops = [] if args.mode == "chat" else BASE_STOPS
        t0 = time.time()
        outputs = gen.generate(prompts, args.max_new_tokens, stops, args.batch_size)
        records = make_records(rows, outputs, getattr(gen, "meta", None))
        n = len(records)
        acc = sum(r["correct"] for r in records) / max(1, n)
        summary = {"model": args.model, "tag": tag, "task": task, "mode": args.mode, "shots": args.shots if args.mode == "base" else 0,
                   "backend": args.backend, "max_new_tokens": args.max_new_tokens,
                   "n": n, "accuracy": acc, "stderr": math.sqrt(acc * (1 - acc) / max(1, n)),
                   "avg_output_chars": sum(len(r["output"]) for r in records) / max(1, n), **length_summary(records),
                   "seconds": time.time() - t0}
        if by_source(records):
            summary["by_source"] = by_source(records)
        with open(os.path.join(out_dir, f"{task}_{args.mode}.json"), "w") as f:
            json.dump({"summary": summary, "records": records}, f, indent=1, ensure_ascii=False)
        with open("results/summary.jsonl", "a") as f:
            f.write(json.dumps(summary) + "\n")
        lengths = (f"; {summary['mean_new_tokens']:.0f} new tokens on average, {summary['cut_at_limit']:.1%} cut at the limit"
                   if "cut_at_limit" in summary else "")
        print(f"[{tag}] {task} {args.mode}: {acc:.3%} ± {summary['stderr']:.3%} (n={n}){lengths}")

    if args.nll:
        if args.backend != "hf":
            raise SystemExit("--nll needs --backend hf")
        all_rows = read_jsonl(args.nll)
        rows = [r for r in map(problem_solution, all_rows) if r is not None]
        if len(rows) < len(all_rows):
            print(f"--nll: skipped {len(all_rows) - len(rows)} of {len(all_rows)} rows with a system prompt or several turns")
        rows = rows[: args.limit or None]
        nll, n_tok = gen.nll(rows, args.batch_size, args.max_model_len)
        summary = {"model": args.model, "tag": tag, "task": f"nll:{os.path.basename(args.nll)}", "mode": "nll",
                   "n": len(rows), "nll_per_token": nll, "tokens": n_tok}
        with open("results/summary.jsonl", "a") as f:
            f.write(json.dumps(summary) + "\n")
        print(f"[{tag}] NLL/token on {args.nll}: {nll:.4f} over {n_tok} tokens")


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    main()
