"""Pretraining and midtraining (annealing) loop for the from-scratch model.

    # pretrain: warmup -> stable, never decays (decay_start_frac=1.0)
    python -m mathlm.train.pretrain configs/pretrain_100m.yaml
    # midtrain: start from the stable checkpoint, switch mixture, decay LR to 10% over the run
    python -m mathlm.train.pretrain configs/midtrain_100m.yaml
    # resume an interrupted run
    python -m mathlm.train.pretrain configs/pretrain_100m.yaml --set init_from=resume
    # resume if out_dir already has a checkpoint, else start as init_from says: a preempted Colab
    # session or a PBS job past its walltime reruns the same command (scripts/colab_*, scripts/nscc_*)
    python -m mathlm.train.pretrain configs/midtrain_100m.yaml --set auto_resume=true
    # any config key can be overridden on the command line
    python -m mathlm.train.pretrain configs/pretrain_100m.yaml --set micro_batch_size=4 --set compile=false
    # several GPUs on one node (on NSCC, submit with scripts/nscc_train.sh). micro_batch_size is per GPU. With tokens_per_step
    # in the config, grad_accum follows the GPU count, so the schedule stays the same and a run can move between GPU counts
    torchrun --standalone --nproc_per_node=4 -m mathlm.train.pretrain configs/pretrain_545m.yaml

The loop is deliberately plain: AdamW, WSD schedule, bf16 autocast, grad accumulation, DDP,
chunked cross-entropy, checkpoint/resume, per-source validation loss, HF export at the end.
Which architecture to train comes from the model config (`arch: qwen3_5` is the hybrid in model35.py).
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import time
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from ..data.loader import MixtureLoader
from ..losses import chunked_cross_entropy
from ..model import build_model, model_from_dict
from .common import (RunLogger, autocast_ctx, configure_optimizer, load_checkpoint, load_config, lr_at,
                     pick_device, pick_dtype, save_checkpoint, set_seed, unwrap)


@dataclass
class PretrainConfig:
    out_dir: str = "out/pretrain_100m"
    run_name: str = ""
    model: str = "configs/model/100m.yaml"
    model_overrides: dict = field(default_factory=dict)   # wins over the model file, e.g. {"precision": "fp32"}
    init_from: str = "scratch"          # scratch | resume | path/to/ckpt.pt
    auto_resume: bool = False           # if out_dir/ckpt.pt exists, resume it instead of init_from
    load_optimizer: bool = True         # when init_from is a checkpoint path (midtrain keeps Adam moments)
    data_dir: str = "data/pretrain"
    preread_data: bool = True           # read the training shards once at the start, see MixtureLoader.preread
    mixture: dict = field(default_factory=lambda: {"fineweb_edu": 0.75, "finemath": 0.25})
    seq_len: int = 2048
    micro_batch_size: int = 8
    grad_accum: int = 4
    tokens_per_step: int = 0            # > 0 replaces grad_accum, which is then worked out from the GPU count
    total_tokens: float = 2e9
    lr: float = 2e-3
    min_lr_ratio: float = 0.1
    warmup_steps: int = 500
    decay_start_frac: float = 1.0       # 1.0 = stay in the stable phase; midtrain uses 0.0
    decay_type: str = "1-sqrt"
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    log_interval: int = 10
    eval_interval: int = 500
    eval_batches: int = 20
    save_interval: int = 1000
    sample_at_eval: bool = True
    tokenizer: str = "tokenizer/qwen38-math96k"   # the student vocab (data/build_vocab.py); must match the data
    export_hf: bool = True
    compile: bool = True
    stop_after_steps: int = 0           # stop early and save, keeping the schedule of the full run (probes, resume tests)
    device: str = "auto"
    dtype: str = "auto"                 # bf16 on cuda, fp32 elsewhere
    lm_head_autocast: bool = True       # false = lm_head + loss in fp32/TF32 (the old path), only for timing it
    loss_chunk: int = 1024
    loss_checkpoint: bool = False       # recompute the token table in backward: saves vocab x 4 bytes per token, for a 16 GB card
    loss_fused: bool = False            # torch's F.linear_cross_entropy, gradients finished in the forward: the same saving with no recompute. torch 2.14.1 has it
    seed: int = 0
    wandb: bool = False
    wandb_project: str = "mathlm"


SAMPLE_PROMPTS = ["Question: What is 17 + 26?\nAnswer:", "Let f(x) = x^2 + 3x. Then f'(x) ="]


def lm_loss(model, x: torch.Tensor, y: torch.Tensor, cfg: PretrainConfig, device: str, dtype: torch.dtype):
    """(summed next-token CE, token count). The lm_head matmul is most of the compute at 100M: under
    autocast it runs in bf16; outside it the fp32 hidden states make it fp32/TF32, about half the speed."""
    with autocast_ctx(device, dtype):
        h = model(x)
    if not cfg.lm_head_autocast:
        h = h.float()
    with autocast_ctx(device, dtype) if cfg.lm_head_autocast else contextlib.nullcontext():
        return chunked_cross_entropy(h.reshape(-1, h.size(-1)), unwrap(model).lm_head.weight, y.reshape(-1),
                                     chunk_size=cfg.loss_chunk, checkpointed=cfg.loss_checkpoint, fused=cfg.loss_fused)


def setup_distributed() -> tuple[int, int, int]:
    """(rank, world size, local rank). torchrun sets the environment; a plain `python -m` run is one process."""
    world = int(os.environ.get("WORLD_SIZE", 1))
    if world == 1:
        return 0, 1, 0
    rank, local_rank = int(os.environ["RANK"]), int(os.environ.get("LOCAL_RANK", 0))
    dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    return rank, world, local_rank


def grad_accum_for(cfg: PretrainConfig, world: int) -> int:
    """Micro-batches per step on each GPU. tokens_per_step keeps the step, and so the schedule and learning rate, the same on
    any GPU count it divides evenly. Otherwise grad_accum is taken as given, and tokens per step grow with the GPU count."""
    if not cfg.tokens_per_step:
        return cfg.grad_accum
    per_micro_batch = cfg.micro_batch_size * cfg.seq_len * world
    accum, rest = divmod(cfg.tokens_per_step, per_micro_batch)
    if rest or accum < 1:
        raise ValueError(f"tokens_per_step={cfg.tokens_per_step:,} is not a multiple of micro_batch_size x seq_len x GPUs = "
                         f"{cfg.micro_batch_size} x {cfg.seq_len} x {world} = {per_micro_batch:,}")
    return accum


def check_replicas(model, world: int) -> None:
    """Identical gradients keep the replicas identical. Fail loudly at a save rather than train on with diverged weights."""
    total = sum(p.detach().sum(dtype=torch.float64) for p in model.parameters())
    seen = [torch.zeros_like(total) for _ in range(world)]
    dist.all_gather(seen, total)
    if any(float(x) != float(seen[0]) for x in seen):
        raise RuntimeError(f"replicas diverged: parameter sums {[float(x) for x in seen]}")


def tokenizer_sha256(path: str) -> str | None:
    p = os.path.join(path, "tokenizer.json")
    if not os.path.isfile(p):
        return None
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


@torch.no_grad()
def evaluate(model, cfg: PretrainConfig, device: str, dtype: torch.dtype) -> dict[str, float]:
    model.eval()
    out: dict[str, float] = {}
    total_loss, total_n = 0.0, 0
    for name in cfg.mixture:
        loader = MixtureLoader(cfg.data_dir, {name: 1.0}, cfg.seq_len, cfg.micro_batch_size, split="val",
                               seed=1234, device=device)
        loss_sum, n_sum = 0.0, 0
        for _ in range(cfg.eval_batches):
            x, y = loader.next_batch()
            ls, n = lm_loss(model, x, y, cfg, device, dtype)
            loss_sum += float(ls)
            n_sum += int(n)
        out[f"val/{name}"] = loss_sum / max(1, n_sum)
        total_loss += loss_sum
        total_n += n_sum
    out["val/mean"] = total_loss / max(1, total_n)
    model.train()
    return out


@torch.no_grad()
def sample(model, tokenizer, device: str, max_new_tokens: int = 48) -> list[str]:
    model.eval()
    outs = []
    for p in SAMPLE_PROMPTS:
        ids = torch.tensor([tokenizer.encode(p, add_special_tokens=False)], device=device)
        gen = unwrap(model).generate(ids, max_new_tokens=max_new_tokens, temperature=0.8, top_k=50,
                                     eos_id=tokenizer.convert_tokens_to_ids("<|endoftext|>"))
        outs.append(tokenizer.decode(gen[0].tolist()))
    model.train()
    return outs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", nargs="?", default=None)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()
    cfg = load_config(PretrainConfig, args.config, args.set)

    rank, world, local_rank = setup_distributed()
    say = print if rank == 0 else (lambda *a, **k: None)
    device = pick_device(cfg.device)
    if device == "cuda" and world > 1:
        device = f"cuda:{local_rank}"
    dtype = pick_dtype(cfg.dtype, device)
    set_seed(cfg.seed)
    if device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # ---- model -------------------------------------------------------------------
    start_step, tokens_seen, loader_state = 0, 0, None
    ckpt_path = os.path.join(cfg.out_dir, "ckpt.pt")
    init_from = cfg.init_from
    if cfg.auto_resume and os.path.exists(ckpt_path):
        init_from = "resume"
        say(f"auto_resume: resuming {ckpt_path}")
    if init_from == "scratch":
        model = build_model(cfg.model, cfg.model_overrides)
        ckpt = None
    else:
        path = ckpt_path if init_from == "resume" else init_from
        ckpt = load_checkpoint(path, "cpu")
        model = model_from_dict({**ckpt["model_config"], **cfg.model_overrides})
        model.load_state_dict(ckpt["model"])
        if init_from == "resume":
            start_step, tokens_seen = ckpt["step"], ckpt["tokens"]
            loader_state = ckpt["extra"].get("loader")
        say(f"loaded weights from {path} (step {ckpt['step']}, {ckpt['tokens']/1e9:.3f}B tokens)")
    model.to(device)
    n_total, n_nonemb = model.num_params(), model.num_params(non_embedding=True)
    say(f"model: {n_total/1e6:.1f}M params ({n_nonemb/1e6:.1f}M non-embedding), device={device}, dtype={dtype}, gpus={world}")

    # ---- optimizer / schedule ------------------------------------------------------
    optimizer = configure_optimizer(model, cfg.lr, cfg.weight_decay, (cfg.beta1, cfg.beta2), device)
    if ckpt is not None and ckpt.get("optimizer") and (init_from == "resume" or cfg.load_optimizer):
        optimizer.load_state_dict(ckpt["optimizer"])
        say("loaded optimizer state")
    grad_accum = grad_accum_for(cfg, world)
    tokens_per_rank = cfg.micro_batch_size * grad_accum * cfg.seq_len
    tokens_per_step = tokens_per_rank * world
    max_steps = math.ceil(cfg.total_tokens / tokens_per_step)
    say(f"tokens/step={tokens_per_step:,} (grad_accum={grad_accum})  max_steps={max_steps:,}  total_tokens={max_steps*tokens_per_step/1e9:.3f}B")

    if cfg.compile and device.startswith("cuda"):
        model = torch.compile(model)
    plain = model       # for evaluation and samples, which run on rank 0 alone
    if world > 1:       # copies rank 0's weights to the others. The buffers are the same everywhere, so they need no syncing
        model = DistributedDataParallel(model, device_ids=[local_rank] if device.startswith("cuda") else None,
                                        broadcast_buffers=False, gradient_as_bucket_view=True)

    # ---- data --------------------------------------------------------------------
    vocab = unwrap(model).config.vocab_size
    tok_sha = tokenizer_sha256(cfg.tokenizer)
    for name in cfg.mixture:        # fail here with a readable message, not as an index error in the embedding
        with open(os.path.join(cfg.data_dir, name, "meta.json")) as f:
            meta = json.load(f)
        data_tok, data_sha = meta.get("tokenizer"), meta.get("tokenizer_sha256")
        top = int(np.memmap(os.path.join(cfg.data_dir, name, "val.bin"), dtype=np.uint32, mode="r").max())
        if top >= vocab:
            raise ValueError(f"{name}: token id {top} >= vocab_size {vocab}. The data was tokenized with "
                             f"{data_tok}; the model's vocab_size must be that tokenizer's padded vocab.")
        if data_sha and tok_sha and data_sha != tok_sha:
            raise ValueError(f"{name} was tokenized with {data_tok} (sha256 {data_sha[:12]}), but {cfg.tokenizer} "
                             f"has sha256 {tok_sha[:12]}: the ids mean different tokens")
        if not (data_sha and tok_sha) and data_tok != cfg.tokenizer:
            say(f"warning: {name} was tokenized with {data_tok}, but samples/export use {cfg.tokenizer}")
    # All processes keep the same sampler state, so rank 0's checkpoint resumes them all, also on another GPU count
    loader = MixtureLoader(cfg.data_dir, cfg.mixture, cfg.seq_len, cfg.micro_batch_size, split="train",
                           seed=cfg.seed, device=device, rank=rank, world=world)
    if loader_state:
        loader.load_state_dict(loader_state)
    say("train mixture:", loader.describe())
    if cfg.preread_data:    # every process reads, since they share the page cache: whichever is behind finds the data there
        gib, seconds = loader.preread()
        say(f"read {gib:.2f} GiB of training data in {seconds:.0f} s")
    tokenizer = None
    if rank == 0 and (cfg.sample_at_eval or cfg.export_hf):
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(cfg.tokenizer)

    logger = RunLogger(cfg.out_dir, cfg, cfg.wandb, cfg.wandb_project, cfg.run_name) if rank == 0 else None
    flops_per_token = unwrap(model).flops_per_token(cfg.seq_len)

    def save(step: int):
        if world > 1:
            check_replicas(model, world)
        if rank == 0:
            save_checkpoint(ckpt_path, model, optimizer, step, tokens_seen, cfg, {"loader": loader.state_dict()})
            print(f"saved {ckpt_path}")

    # ---- loop --------------------------------------------------------------------
    model.train()
    t_last, tokens_last = time.time(), tokens_seen
    data_s, batch_s, last_batch_s = 0.0, 0.0, 0.0       # since the last log row
    for step in range(start_step, max_steps):
        lr = lr_at(step, max_steps, cfg.lr, cfg.warmup_steps, cfg.decay_start_frac, cfg.min_lr_ratio, cfg.decay_type)
        for g in optimizer.param_groups:
            g["lr"] = lr

        loss_acc = 0.0
        for i in range(grad_accum):
            t0 = time.perf_counter()
            # DDP averages the gradients over GPUs in the backward that is not under no_sync, the step's last
            with model.no_sync() if world > 1 and i < grad_accum - 1 else contextlib.nullcontext():
                x, y = loader.next_batch()
                t1 = time.perf_counter()
                loss_sum, _ = lm_loss(model, x, y, cfg, device, dtype)
                loss = loss_sum / tokens_per_rank
                loss.backward()
            loss_acc += loss.item()     # waits for the GPU, so t2 is when this micro-batch really ended
            t2 = time.perf_counter()
            data_s += t1 - t0
            if i < grad_accum - 1:
                batch_s += t2 - t1
            else:
                last_batch_s += t2 - t1
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=world == 1)     # under DDP they stay in the buckets, or accumulating would hold a second copy
        tokens_seen += tokens_per_step

        if step % cfg.log_interval == 0:
            if world > 1:           # log the mean over GPUs, so the loss covers all of the step's tokens
                mean_loss = torch.tensor(loss_acc, device=device)
                dist.all_reduce(mean_loss)
                loss_acc = mean_loss.item() / world
            if rank == 0:
                now = time.time()
                tps = (tokens_seen - tokens_last) / max(1e-9, now - t_last)
                steps = (tokens_seen - tokens_last) / tokens_per_step
                t_last, tokens_last = now, tokens_seen
                # Rank 0's times per micro-batch. Reading one, one that does not sync, and the step's last, which under DDP also waits for
                # the gradient averaging and the other GPU. A step's first micro-batch also carries the GPU work of the Adam step before it.
                rec = {"train/loss": loss_acc, "lr": lr, "grad_norm": float(grad_norm), "tokens": tokens_seen,
                       "tok_per_s": tps, "tflops": flops_per_token * tps / 1e12, "data_ms": data_s / (steps * grad_accum) * 1e3,
                       "batch_ms": batch_s / max(1, steps * (grad_accum - 1)) * 1e3, "last_batch_ms": last_batch_s / steps * 1e3}
                if device.startswith("cuda"):
                    rec["gpu_gb"] = torch.cuda.max_memory_allocated() / 2**30
                logger.log(rec, step=step)
            data_s, batch_s, last_batch_s = 0.0, 0.0, 0.0

        last = step == max_steps - 1
        if rank == 0 and cfg.eval_interval > 0 and (step % cfg.eval_interval == 0 or last) and step > start_step:
            logger.log(evaluate(plain, cfg, device, dtype), step=step)
            if cfg.sample_at_eval and tokenizer is not None:
                for s in sample(plain, tokenizer, device):
                    print("  sample:", repr(s[:300]))
        if cfg.save_interval > 0 and (step % cfg.save_interval == 0 or last) and step > start_step:
            save(step + 1)
        if cfg.stop_after_steps and step + 1 - start_step >= cfg.stop_after_steps:
            if cfg.save_interval > 0:
                save(step + 1)
            say(f"stop_after_steps: stopping after step {step + 1} of {max_steps}")
            break

    # ---- export ------------------------------------------------------------------
    if rank == 0 and cfg.export_hf and not cfg.stop_after_steps:
        hf_dir = os.path.join(cfg.out_dir, "hf")
        unwrap(model).save_hf(hf_dir, cfg.tokenizer)
        print(f"exported HF checkpoint to {hf_dir}")
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
