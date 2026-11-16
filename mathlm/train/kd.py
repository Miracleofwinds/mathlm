"""Offline distillation from stored teacher targets, on the answer tokens only:

    python -m mathlm.train.kd configs/kd_fkl_545m.yaml        # step 1: forward KL on the 4B's own solutions
    python -m mathlm.train.kd configs/kd_rkl_545m.yaml        # step 2: reverse KL on the student's own samples

The student starts from the second midtrain (out/midtrain2_545m/hf), which was in effect SFT at scale: 80% of its 1.7B tokens
were the 4B's solutions, as hard labels. The earlier SFT runs (SFT-M, SFT-C) are not a start here.

targets_dir is data/score_teacher.py's output: rows the teacher read once, and per completion token its top-20 tokens and
the mass of the rest, in the student's vocabulary (or a one-hot target where the student's tokens split a teacher token).
`loss` says what the student learns from them (losses.kd_terms):
    fkl  KL(teacher || student) over those 21 bins. Sampled from the teacher, the stage1 solutions estimate this direction;
    rkl  KL(student || teacher) over the same bins. Sampled from the student (score_teacher --all-rows: wrong and cut samples
         too), they estimate this one: on-policy distillation, with the next token's expectation taken exactly, so with no
         policy gradient. The prefix is data, as in GKD;
    ce   the token itself, a baseline on the same rows.
A position without a teacher distribution trains on its token whatever the loss. The log has all three for each step
(train/ce, train/fkl, train/rkl) and for each scored val set (val/<name>/ce, ...), whatever the run trains on, so a run also
shows what it does to the other direction.

Rows, batching, the model's kernel, resuming and the HF export work as in train/sft.py, whose helpers this uses: the prompt
is the student's chat format with the boxed instruction, the completion the solution and <|im_end|> (none for a cut sample),
and every completion is checked to be, token for token, the one the teacher scored.
"""
from __future__ import annotations

import argparse
import math
import os
import random
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from ..chat import MATH_INSTRUCTION, end_token_ids, was_cut
from ..data.score_teacher import TeacherTargets
from ..losses import KD_LOSSES, chunked_kd_loss
from .common import RunLogger, autocast_ctx, configure_optimizer, load_config, lr_at, pick_device, pick_dtype, set_seed
from .sft import Example, collate, export_hf, load_model, micro_batches, own_model, row_pieces, save_state


@dataclass
class KDConfig:
    out_dir: str = "out/kd_fkl_545m"
    run_name: str = ""
    model: str = "out/midtrain2_545m/hf"
    precision: str = "auto"             # a Qwen3.5 model's kernel (model35.py): auto is fla_fused on CUDA, fp32 elsewhere
    tokenizer: str = ""                 # defaults to the model's directory
    targets_dir: str = "data/stage1/qwen35_4b/scores/train"
    val_targets: str = ""               # scored val sets, NAME=DIR[,NAME=DIR...]: each logs val/NAME/ce, fkl and rkl
    loss: str = "fkl"                   # fkl | rkl | ce
    logp_floor: float = -30.0           # rkl counts a teacher log-probability below this as this, so it stays finite
    instruction: str = MATH_INSTRUCTION
    epochs: float = 1.0
    max_len: int = 4096
    rows_per_step: int = 63
    micro_batch_tokens: int = 12288     # padded tokens per micro-batch (0: micro_batch_size rows)
    micro_batch_size: int = 8
    lr: float = 4e-5
    min_lr_ratio: float = 0.1
    warmup_frac: float = 0.03
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    log_interval: int = 10
    eval_interval: int = 100            # also evaluates before the first step and after the last
    eval_rows: int = 1000               # > 0: a fixed random sample of this many rows of each val set; 0: all of them
    save_interval: int = 0
    auto_resume: bool = False
    stop_after_steps: int = 0
    loss_chunk: int = 1024              # positions per logits chunk
    device: str = "auto"
    dtype: str = "auto"
    seed: int = 0
    wandb: bool = False
    wandb_project: str = "mathlm"


@dataclass
class Scored(Example):
    ref: tuple = (None, -1)             # (TeacherTargets, row index): where the row's teacher targets are


# --------------------------------------------------------------------------- data
def encode_each(rows: list[dict], tok, instruction: str, max_len: int, chunk: int = 4096) -> list[Example | None]:
    """sft.encode_rows' example for each row, in order: None for a row left with nothing to train within max_len."""
    pieces = [row_pieces(r, instruction) for r in rows]
    texts = [text for p in pieces for text, _ in p]
    ids_flat = []
    for i in range(0, len(texts), chunk):
        ids_flat += tok(texts[i:i + chunk], add_special_tokens=False)["input_ids"]
    out, k = [], 0
    for row, p in zip(rows, pieces):
        ids, labels = [], []
        for _, trained in p:
            ids += ids_flat[k]
            labels += ids_flat[k] if trained else [-100] * len(ids_flat[k])
            k += 1
        ids, labels = ids[:max_len], labels[:max_len]
        n = sum(1 for y in labels[1:] if y != -100)
        out.append(Example(ids, labels, row.get("source", "all"), n) if n else None)
    return out


def scored_examples(out_dir: str, tok, instruction: str, max_len: int, source: str = "") -> tuple[list[Scored], int]:
    """(examples, rows dropped): the rows score_teacher wrote to out_dir, each with its teacher targets. A completion that is
    not, token for token, the one the teacher scored stops the run."""
    tt = TeacherTargets(out_dir)
    if not len(tt):
        raise SystemExit(f"{out_dir} holds no done part of score_teacher")
    out, dropped = [], 0
    for i, ex in enumerate(encode_each(tt.rows, tok, instruction, max_len)):
        if ex is None:
            dropped += 1
            continue
        stored = tt.targets(i)["ids"]
        comp = [t for t, y in zip(ex.ids, ex.labels) if y != -100]
        if comp != stored[:len(comp)].tolist() or (len(comp) < len(stored) and len(ex.ids) < max_len):
            raise SystemExit(f"{out_dir}: row {i} ({tt.rows[i].get('id')}) is not tokenized as the teacher scored it")
        out.append(Scored(ex.ids, ex.labels, source or ex.source, ex.n_trained, (tt, i)))
    return out, dropped


def describe(examples: list[Scored]) -> str:
    rows = [ex.ref[0].rows[ex.ref[1]] for ex in examples]
    pos = sum(ex.n_trained for ex in examples)
    hard = sum(int(ex.ref[0].targets(ex.ref[1])["hard"][:ex.n_trained].sum()) for ex in examples)
    return (f"{len(rows):,} rows ({sum(not r.get('correct', True) for r in rows):,} wrong, {sum(map(was_cut, rows)):,} cut), "
            f"{pos:,} positions, {hard / max(1, pos):.2%} hard labels")


def collate_targets(batch: list[Scored], device: str) -> dict[str, torch.Tensor]:
    """The teacher targets of a micro-batch's trained positions, in the order kd_loss reads them: row by row, each row's
    completion tokens in order (its first n_trained, if max_len cut it)."""
    parts = [(ex.ref[0].targets(ex.ref[1]), ex.n_trained) for ex in batch]

    def cat(name, dtype):
        return torch.from_numpy(np.concatenate([np.asarray(t[name][:n], dtype=dtype) for t, n in parts])).to(device)

    return {"tok": cat("ids", np.int64), "hard": cat("hard", np.bool_), "top_ids": cat("top_ids", np.int64),
            "top_logp": cat("top_logp", np.float32), "log_rest": cat("log_rest", np.float32)}


# --------------------------------------------------------------------------- loss
def kd_loss(model, ids: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor, tg: dict, cfg: KDConfig, device: str,
            dtype) -> torch.Tensor:
    """[4] sums over the micro-batch's trained targets (losses.chunked_kd_loss): cfg.loss, then ce, fkl and rkl."""
    with autocast_ctx(device, dtype):
        h = model(ids) if own_model(model) else model.model(input_ids=ids, attention_mask=mask).last_hidden_state
        targets = F.pad(labels[:, 1:], (0, 1), value=-100).reshape(-1)
        sel = targets != -100
        if not torch.equal(targets[sel], tg["tok"]):
            raise RuntimeError("the teacher targets do not line up with the micro-batch's trained tokens")
        return chunked_kd_loss(h.reshape(-1, h.size(-1))[sel], model.lm_head.weight, tg["tok"], tg["hard"], tg["top_ids"],
                               tg["top_logp"], tg["log_rest"], cfg.loss, cfg.loss_chunk, cfg.logp_floor)


@torch.no_grad()
def evaluate(model, sets: dict[str, list[Scored]], cfg: KDConfig, pad_id: int, device: str, dtype) -> dict[str, float]:
    model.eval()
    out = {}
    for name, examples in sets.items():
        total, n = torch.zeros(4, dtype=torch.float64), 0
        for mb in micro_batches(examples, list(range(len(examples))), cfg.micro_batch_size, cfg.micro_batch_tokens):
            batch = [examples[i] for i in mb]
            total += kd_loss(model, *collate(batch, pad_id, device), collate_targets(batch, device), cfg, device,
                             dtype).cpu().double()
            n += sum(ex.n_trained for ex in batch)
        out.update({f"val/{name}/{k}": float(total[j + 1]) / max(1, n) for j, k in enumerate(KD_LOSSES)})
    model.train()
    return out


# --------------------------------------------------------------------------- loop
def train(cfg: KDConfig) -> None:
    if cfg.loss not in KD_LOSSES:
        raise SystemExit(f"loss={cfg.loss!r}: choose one of {', '.join(KD_LOSSES)}")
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
          f"({kernel}), device={device}, dtype={dtype}; loss {cfg.loss}")

    t = time.time()
    train_set, dropped = scored_examples(cfg.targets_dir, tok, cfg.instruction, cfg.max_len)
    print(f"train: {describe(train_set)} from {cfg.targets_dir}" + (f"; {dropped} rows dropped" if dropped else ""))
    val_sets = {}
    for item in filter(None, (s.strip() for s in cfg.val_targets.split(","))):
        name, _, path = item.partition("=")
        if not name or not path:
            raise SystemExit(f"val_targets: {item!r} is not NAME=DIR")
        examples, _ = scored_examples(path, tok, cfg.instruction, cfg.max_len, source=name)
        if 0 < cfg.eval_rows < len(examples):
            examples = random.Random(1234).sample(examples, cfg.eval_rows)
        val_sets[name] = examples
        print(f"val/{name}: {describe(examples)} from {path}")
    print(f"tokenized and checked against the teacher's tokens in {time.time() - t:.0f} s")

    rows_per_step = cfg.rows_per_step or cfg.micro_batch_size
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

    if val_sets and cfg.eval_interval > 0 and start_step == 0:
        logger.log(evaluate(model, val_sets, cfg, pad_id, device, dtype), step=0)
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

        sums = torch.zeros(4, dtype=torch.float64)
        batches = micro_batches(train_set, idx, cfg.micro_batch_size, cfg.micro_batch_tokens)
        for mb in batches:
            batch = [train_set[i] for i in mb]
            ids, labels, mask = collate(batch, pad_id, device)
            total = kd_loss(model, ids, labels, mask, collate_targets(batch, device), cfg, device, dtype)
            (total[0] / n_trained).backward()
            sums += total.detach().cpu().double()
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
            rec = {"train/loss": float(sums[0]) / n_trained, **{f"train/{k}": float(sums[j + 1]) / n_trained
                                                                  for j, k in enumerate(KD_LOSSES)},
                   "lr": lr, "grad_norm": float(gn), "tokens": tokens_seen,
                   "tok_per_s": real / (time.time() - window["t"]), "pad_frac": 1 - real / max(1, window["padded"]),
                   "micro_batches": window["micro_batches"] / window["steps"]}
            if device.startswith("cuda"):
                rec["gpu_gb"] = torch.cuda.max_memory_allocated() / 2**30
            logger.log(rec, step=step)
            window = {"t": time.time(), "tokens": tokens_seen, "padded": 0, "micro_batches": 0, "steps": 0}
        if val_sets and cfg.eval_interval > 0 and ((step + 1) % cfg.eval_interval == 0 or last):
            logger.log(evaluate(model, val_sets, cfg, pad_id, device, dtype), step=step + 1)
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
    print(f"saved the distilled model to {hf_dir}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", nargs="?", default=None)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()
    train(load_config(KDConfig, args.config, args.set))


if __name__ == "__main__":
    main()
