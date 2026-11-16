"""Supervised fine-tuning with the loss on the assistant's tokens only.

    python -m mathlm.train.sft configs/sft_m_545m.yaml
    python -m mathlm.train.sft configs/sft_c_545m.yaml --set auto_resume=true     # continue from out_dir/ckpt.pt if it is there
    python -m mathlm.train.sft configs/sft_100m.yaml --set model=Qwen/Qwen3.5-0.8B-Base --set out_dir=out/sft_qwen35_08b

The model trains in this repo's own implementation, as in pretraining: model35.py for a Qwen3.5 checkpoint (with `precision`,
fla_fused on CUDA, whose gradients are checked against the fp32 kernel), model.py for Qwen3 / Qwen2. Any other architecture
falls back to transformers. The result is an HF checkpoint in out_dir/hf whose generation stops at <|im_end|>; out_dir also keeps
log.jsonl, config.json (the run's settings) and ckpt.pt (weights, Adam state and data order, for resuming).

Data: jsonl rows of two kinds, freely mixed (mathlm/chat.py writes both formats):
  {"problem", "solution"}   one turn; `instruction` is appended to the problem, as run_eval's chat mode asks
  + "prefix"                the assistant's turn starts with this text, which is context: the loss covers only the
                            solution that follows it (mathlm/data/fixset.py's loop rows, a continuation after a loop)
  {"messages": [...]}       a conversation rendered as it is, system turn included and nothing added; every assistant
                            turn is trained
An optional "source" field splits the validation loss into val/<source>.

Batching: each step takes rows_per_step rows from a shuffled order (a new shuffle each epoch), sorts them by length and cuts
micro-batches of at most micro_batch_tokens padded tokens (or of micro_batch_size rows). The step's loss is the sum over its
trained tokens divided by their count, so the gradient does not depend on how the step is cut: sorting only removes padding.
Rows are right-padded with no attention mask, which is exact here: every layer is causal, so padding after a row cannot
reach it, and padded positions carry no loss.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from collections import defaultdict
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ..chat import MATH_INSTRUCTION, end_token_ids, format_conversation, format_example, was_cut
from ..data.problem_sets import read_jsonl
from ..losses import chunked_cross_entropy
from .common import RunLogger, autocast_ctx, configure_optimizer, load_config, lr_at, pick_device, pick_dtype, set_seed


@dataclass
class SFTConfig:
    out_dir: str = "out/sft_100m"
    run_name: str = ""
    model: str = "out/midtrain_100m/hf"
    precision: str = "auto"             # a Qwen3.5 model's kernel (model35.py): auto is fla_fused on CUDA, fp32 elsewhere
    tokenizer: str = ""                 # defaults to the model's directory
    train_jsonl: str = "data/sft/train.jsonl"
    val_jsonl: str = ""
    instruction: str = MATH_INSTRUCTION    # appended to every {problem, solution} row; "" to disable
    epochs: float = 2.0
    max_len: int = 2048
    rows_per_step: int = 0              # rows per optimizer step; 0 means micro_batch_size x grad_accum
    micro_batch_tokens: int = 0         # > 0: cut each step into micro-batches of at most this many padded tokens
    micro_batch_size: int = 8           # rows per micro-batch when micro_batch_tokens is 0
    grad_accum: int = 2
    lr: float = 1e-4
    min_lr_ratio: float = 0.1
    warmup_frac: float = 0.03
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    log_interval: int = 10
    eval_interval: int = 200            # also evaluates before the first step and after the last
    eval_rows: int = 0                  # > 0: a fixed random sample of this many val rows; 0: all of them
    save_interval: int = 0              # steps between checkpoints; one is always written at the end
    auto_resume: bool = False           # if out_dir/ckpt.pt exists, continue from it
    stop_after_steps: int = 0           # stop early (with a checkpoint), keeping the full run's schedule: for resume tests
    loss_chunk: int = 1024
    loss_fused: bool = True             # torch's F.linear_cross_entropy where it exists, else the chunked loss with recompute
    device: str = "auto"
    dtype: str = "auto"
    seed: int = 0
    wandb: bool = False
    wandb_project: str = "mathlm"


@dataclass
class Example:
    ids: list[int]
    labels: list[int]           # -100 on context
    source: str
    n_trained: int              # targets that carry loss: labels[1:] that are not -100


# --------------------------------------------------------------------------- data
def row_pieces(row: dict, instruction: str) -> list[tuple[str, bool]]:
    if "messages" in row:
        return format_conversation(row["messages"])
    prompt, completion = format_example(row["problem"], row["solution"], instruction or None, ends=not was_cut(row))
    if row.get("prefix"):
        return [(prompt, False), (row["prefix"], False), (completion, True)]
    return [(prompt, False), (completion, True)]


def encode_rows(rows: list[dict], tok, instruction: str, max_len: int, chunk: int = 4096) -> tuple[list[Example], int]:
    """(examples, rows dropped). Each piece is tokenized on its own, so the trained span is exact: ChatML's special tokens
    split the text the same way when it is tokenized whole (tests/test_sft.py checks this). Rows are cut at max_len; a row
    left with no trained token is dropped."""
    pieces = [row_pieces(r, instruction) for r in rows]
    texts = [text for p in pieces for text, _ in p]
    ids_flat = []
    for i in range(0, len(texts), chunk):
        ids_flat += tok(texts[i:i + chunk], add_special_tokens=False)["input_ids"]
    out, dropped, k = [], 0, 0
    for row, p in zip(rows, pieces):
        ids, labels = [], []
        for _, trained in p:
            t = ids_flat[k]
            k += 1
            ids += t
            labels += t if trained else [-100] * len(t)
        ids, labels = ids[:max_len], labels[:max_len]
        n = sum(1 for y in labels[1:] if y != -100)
        if n == 0:
            dropped += 1
            continue
        out.append(Example(ids, labels, row.get("source", "all"), n))
    return out, dropped


def micro_batches(examples: list[Example], idx: list[int], rows: int, budget: int) -> list[list[int]]:
    """Cut the rows `idx` into micro-batches after sorting them by length: at most `budget` padded tokens each when budget > 0
    (a row longer than that goes alone), else `rows` rows each."""
    idx = sorted(idx, key=lambda i: len(examples[i].ids))
    out, cur = [], []
    for i in idx:
        n = len(examples[i].ids)
        if cur and ((budget > 0 and (len(cur) + 1) * n > budget) or (budget <= 0 and len(cur) == rows)):
            out.append(cur)
            cur = []
        cur.append(i)
    if cur:
        out.append(cur)
    return out


def collate(batch: list[Example], pad_id: int, device: str):
    """(ids, labels, mask), right-padded. Our models ignore the mask (see the module docstring); transformers' take it."""
    L = max(len(e.ids) for e in batch)
    ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), L), -100, dtype=torch.long)
    mask = torch.zeros((len(batch), L), dtype=torch.long)
    for i, e in enumerate(batch):
        ids[i, :len(e.ids)] = torch.tensor(e.ids)
        labels[i, :len(e.labels)] = torch.tensor(e.labels)
        mask[i, :len(e.ids)] = 1
    return ids.to(device), labels.to(device), mask.to(device)


# --------------------------------------------------------------------------- model
def load_model(path: str, precision: str, device: str) -> torch.nn.Module:
    """This repo's implementation of the checkpoint's architecture in fp32, or transformers' for any other."""
    from transformers import AutoConfig

    model_type = AutoConfig.from_pretrained(path).model_type
    if model_type.startswith("qwen3_5"):
        from ..model35 import CausalLM35

        if precision == "auto":
            precision = "fla_fused" if device.startswith("cuda") else "fp32"
        return CausalLM35.from_hf(path, precision=precision)
    if model_type in ("qwen3", "qwen2"):
        from ..model import CausalLM

        return CausalLM.from_hf(path)
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32)


def own_model(model) -> bool:
    from ..model import CausalLM

    return isinstance(model, CausalLM)


def completion_loss(model, ids: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor, cfg: SFTConfig, device: str, dtype):
    """(summed CE over the trained targets, their count). Position t predicts labels[t + 1]."""
    with autocast_ctx(device, dtype):
        if own_model(model):
            h = model(ids)
        else:
            h = model.model(input_ids=ids, attention_mask=mask).last_hidden_state
        targets = F.pad(labels[:, 1:], (0, 1), value=-100)
        fused = cfg.loss_fused and hasattr(F, "linear_cross_entropy")
        return chunked_cross_entropy(h.reshape(-1, h.size(-1)), model.lm_head.weight, targets.reshape(-1),
                                     chunk_size=cfg.loss_chunk, fused=fused, checkpointed=not fused)


@torch.no_grad()
def evaluate(model, examples: list[Example], cfg: SFTConfig, pad_id: int, device: str, dtype) -> dict[str, float]:
    model.eval()
    sums, counts = defaultdict(float), defaultdict(int)
    for source in sorted({e.source for e in examples}):
        idx = [i for i, e in enumerate(examples) if e.source == source]
        for mb in micro_batches(examples, idx, cfg.micro_batch_size, cfg.micro_batch_tokens):
            ls, n = completion_loss(model, *collate([examples[i] for i in mb], pad_id, device), cfg, device, dtype)
            sums[source] += float(ls)
            counts[source] += int(n)
    model.train()
    out = {"val/loss": sum(sums.values()) / max(1, sum(counts.values()))}
    if len(sums) > 1:
        out.update({f"val/{s}": sums[s] / max(1, counts[s]) for s in sums})
    return out


def export_hf(model, tok, out_dir: str) -> None:
    """bf16 HF checkpoint plus tokenizer. Generation stops at <|im_end|> (or <|endoftext|>), the end of an assistant turn."""
    if own_model(model):
        model.save_hf(out_dir, tok.name_or_path)
    else:
        model.save_pretrained(out_dir, state_dict={k: v.to(torch.bfloat16) for k, v in model.state_dict().items()})
        tok.save_pretrained(out_dir)
    ends = end_token_ids(tok)
    path = os.path.join(out_dir, "config.json")
    with open(path) as f:
        config = json.load(f)
    config["eos_token_id"] = ends[0]
    with open(path, "w") as f:
        json.dump(config, f, indent=2)
    pad = tok.pad_token_id if tok.pad_token_id is not None else ends[-1]
    with open(os.path.join(out_dir, "generation_config.json"), "w") as f:
        json.dump({"eos_token_id": ends, "pad_token_id": pad}, f, indent=2)


def save_state(path: str, model, optimizer, step: int, tokens: int, order: list[int], rng: random.Random) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step, "tokens": tokens,
               "order": order, "rng": rng.getstate()}
    torch.save(payload, path + ".tmp")
    os.replace(path + ".tmp", path)


# --------------------------------------------------------------------------- loop
def train(cfg: SFTConfig) -> None:
    device = pick_device(cfg.device)
    dtype = pick_dtype(cfg.dtype, device)
    set_seed(cfg.seed)
    if device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(cfg.tokenizer or cfg.model)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else end_token_ids(tok)[-1]
    model = load_model(cfg.model, cfg.precision, device).to(device)
    kernel = getattr(model.config, "precision", None) or ("torch" if own_model(model) else "transformers")
    print(f"model: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params from {cfg.model}, {type(model).__name__} "
          f"({kernel}), device={device}, dtype={dtype}")

    t = time.time()
    train_rows = read_jsonl(cfg.train_jsonl)
    train_set, dropped = encode_rows(train_rows, tok, cfg.instruction, cfg.max_len)
    val_set = []
    if cfg.val_jsonl:
        val_set, _ = encode_rows(read_jsonl(cfg.val_jsonl), tok, cfg.instruction, cfg.max_len)
        if 0 < cfg.eval_rows < len(val_set):
            val_set = random.Random(1234).sample(val_set, cfg.eval_rows)
    by_source = defaultdict(lambda: [0, 0])
    for e in train_set:
        by_source[e.source][0] += 1
        by_source[e.source][1] += len(e.ids)
    print(f"{len(train_set):,} train rows ({dropped} dropped with nothing to train within max_len={cfg.max_len}), "
          f"{len(val_set):,} val rows, tokenized in {time.time() - t:.0f} s")
    for s, (n, toks) in sorted(by_source.items()):
        print(f"  {s}: {n:,} rows, {toks / 1e6:.2f}M tokens per epoch")

    rows_per_step = cfg.rows_per_step or cfg.micro_batch_size * cfg.grad_accum
    max_steps = math.ceil(len(train_set) * cfg.epochs / rows_per_step)
    warmup = int(cfg.warmup_frac * max_steps)
    print(f"{rows_per_step} rows/step, {max_steps} steps, warmup {warmup}")

    optimizer = configure_optimizer(model, cfg.lr, cfg.weight_decay, (0.9, 0.95), device)
    ckpt_path = os.path.join(cfg.out_dir, "ckpt.pt")
    rng, order, start_step, tokens_seen = random.Random(cfg.seed), [], 0, 0
    if cfg.auto_resume and os.path.exists(ckpt_path):
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_step, tokens_seen, order = state["step"], state["tokens"], state["order"]
        rng.setstate(state["rng"])
        print(f"auto_resume: continuing {ckpt_path} at step {start_step}")
    logger = RunLogger(cfg.out_dir, cfg, cfg.wandb, cfg.wandb_project, cfg.run_name)

    if val_set and cfg.eval_interval > 0 and start_step == 0:
        logger.log(evaluate(model, val_set, cfg, pad_id, device, dtype), step=0)
    model.train()
    window = {"t": time.time(), "tokens": tokens_seen, "padded": 0, "micro_batches": 0, "steps": 0}     # since the last log row
    for step in range(start_step, max_steps):
        lr = lr_at(step, max_steps, cfg.lr, warmup, 0.0, cfg.min_lr_ratio, "cosine")
        for g in optimizer.param_groups:
            g["lr"] = lr
        idx = []
        while len(idx) < rows_per_step:
            if not order:
                order = list(range(len(train_set)))
                rng.shuffle(order)
            take = min(rows_per_step - len(idx), len(order))
            idx, order = idx + order[:take], order[take:]
        n_trained = sum(train_set[i].n_trained for i in idx)

        loss_acc = 0.0
        batches = micro_batches(train_set, idx, cfg.micro_batch_size, cfg.micro_batch_tokens)
        for mb in batches:
            ids, labels, mask = collate([train_set[i] for i in mb], pad_id, device)
            ls, _ = completion_loss(model, ids, labels, mask, cfg, device, dtype)
            (ls / n_trained).backward()
            loss_acc += float(ls.detach()) / n_trained
            window["padded"] += ids.numel()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        tokens_seen += sum(len(train_set[i].ids) for i in idx)
        window["micro_batches"] += len(batches)
        window["steps"] += 1

        last = step == max_steps - 1
        if step % cfg.log_interval == 0 or last:
            real = tokens_seen - window["tokens"]
            rec = {"train/loss": loss_acc, "lr": lr, "grad_norm": float(gn), "tokens": tokens_seen,
                   "tok_per_s": real / (time.time() - window["t"]), "pad_frac": 1 - real / max(1, window["padded"]),
                   "micro_batches": window["micro_batches"] / window["steps"]}
            if device.startswith("cuda"):
                rec["gpu_gb"] = torch.cuda.max_memory_allocated() / 2**30
            logger.log(rec, step=step)
            window = {"t": time.time(), "tokens": tokens_seen, "padded": 0, "micro_batches": 0, "steps": 0}
        if val_set and cfg.eval_interval > 0 and ((step + 1) % cfg.eval_interval == 0 or last):
            logger.log(evaluate(model, val_set, cfg, pad_id, device, dtype), step=step + 1)
            window = {"t": time.time(), "tokens": tokens_seen, "padded": 0, "micro_batches": 0, "steps": 0}
        stop = cfg.stop_after_steps and step + 1 - start_step >= cfg.stop_after_steps
        if last or stop or (cfg.save_interval > 0 and (step + 1) % cfg.save_interval == 0):
            save_state(ckpt_path, model, optimizer, step + 1, tokens_seen, order, rng)
            print(f"saved {ckpt_path} at step {step + 1}")
        if stop:
            print(f"stop_after_steps: stopping after step {step + 1} of {max_steps}")
            return

    hf_dir = os.path.join(cfg.out_dir, "hf")
    export_hf(model, tok, hf_dir)
    print(f"saved SFT model to {hf_dir}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", nargs="?", default=None)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()
    train(load_config(SFTConfig, args.config, args.set))


if __name__ == "__main__":
    main()
