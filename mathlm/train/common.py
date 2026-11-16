"""Shared training plumbing: config loading, device/dtype, optimizer, LR schedule, checkpoints, logging."""
from __future__ import annotations

import contextlib
import json
import math
import os
import time
from dataclasses import asdict, fields, is_dataclass

import torch
from torch.nn.parallel import DistributedDataParallel


# --------------------------------------------------------------------------- config
def _coerce(value: str, target_type):
    if target_type is bool:
        return value.lower() in ("1", "true", "yes", "y")
    if target_type is int:
        return int(float(value))
    if target_type is float:
        return float(value)
    if target_type in (dict, list):
        return json.loads(value)
    return value


def load_config(cls, path: str | None, overrides: list[str] | None = None):
    """Build dataclass `cls` from a YAML file plus `key=value` overrides (dict/list values as JSON)."""
    data = {}
    if path:
        import yaml

        with open(path) as f:
            data = yaml.safe_load(f) or {}
    names = {f.name: f.type for f in fields(cls)}
    for ov in overrides or []:
        k, _, v = ov.partition("=")
        if k not in names:
            raise KeyError(f"unknown config key {k!r}; valid keys: {sorted(names)}")
        t = names[k]
        t = {"bool": bool, "int": int, "float": float, "str": str, "dict": dict, "list": list}.get(t, t) if isinstance(t, str) else t
        data[k] = _coerce(v, t)
    unknown = set(data) - set(names)
    if unknown:
        raise KeyError(f"unknown keys in {path}: {sorted(unknown)}")
    for k, v in data.items():           # YAML reads 1.6e9 (no sign in the exponent) as a string
        if isinstance(v, str) and names[k] in ("float", "int", float, int):
            data[k] = _coerce(v, {"float": float, "int": int}.get(names[k], names[k]))
    return cls(**data)


def config_to_dict(cfg) -> dict:
    return asdict(cfg) if is_dataclass(cfg) else dict(cfg)


# --------------------------------------------------------------------------- device / dtype
def pick_device(pref: str = "auto") -> str:
    if pref != "auto":
        return pref
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def pick_dtype(pref: str, device: str) -> torch.dtype:
    if pref == "auto":
        pref = "bf16" if device.startswith("cuda") else "fp32"
    dtype = {"bf16": torch.bfloat16, "bfloat16": torch.bfloat16, "fp16": torch.float16,
             "fp32": torch.float32, "float32": torch.float32}[pref]
    if dtype == torch.bfloat16 and device.startswith("cuda") and torch.cuda.get_device_capability()[0] < 8:
        # T4 / V100 would emulate bf16 and run many times slower instead of failing
        raise RuntimeError(f"{torch.cuda.get_device_name()} has no bf16 tensor cores; use an A100 / L4 / H100 "
                           "(or dtype=fp32)")
    return dtype


def autocast_ctx(device: str, dtype: torch.dtype):
    if device.startswith("cuda") and dtype != torch.float32:
        return torch.autocast(device_type="cuda", dtype=dtype)
    return contextlib.nullcontext()


def set_seed(seed: int):
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# --------------------------------------------------------------------------- optimizer / schedule
def configure_optimizer(model: torch.nn.Module, lr: float, weight_decay: float, betas: tuple[float, float],
                        device: str) -> torch.optim.AdamW:
    """AdamW with weight decay on matrices/embeddings only (norm gains and biases are not decayed)."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (decay if p.dim() >= 2 else no_decay).append(p)
    groups = [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    fused = device.startswith("cuda")
    return torch.optim.AdamW(groups, lr=lr, betas=betas, fused=fused)


def lr_at(step: int, max_steps: int, lr: float, warmup_steps: int, decay_start_frac: float,
          min_lr_ratio: float, decay_type: str = "1-sqrt") -> float:
    """Warmup-Stable-Decay. decay_start_frac=1.0 means 'never decay' (stop in the stable phase and
    anneal in a separate midtrain run); decay_start_frac=0.0 means 'decay from step 0' (a midtrain run)."""
    if warmup_steps > 0 and step < warmup_steps:
        return lr * (step + 1) / warmup_steps
    decay_start = int(max_steps * decay_start_frac)
    if step < decay_start or decay_start >= max_steps:
        return lr
    p = min(1.0, (step - decay_start) / max(1, max_steps - decay_start))
    if decay_type == "linear":
        f = 1.0 - p
    elif decay_type == "1-sqrt":
        f = 1.0 - math.sqrt(p)
    elif decay_type == "cosine":
        f = 0.5 * (1.0 + math.cos(math.pi * p))
    else:
        raise ValueError(f"unknown decay_type {decay_type!r}")
    floor = min_lr_ratio * lr
    return floor + (lr - floor) * f


# --------------------------------------------------------------------------- checkpoints
def unwrap(model: torch.nn.Module) -> torch.nn.Module:
    """The model itself, from under DistributedDataParallel and torch.compile."""
    if isinstance(model, DistributedDataParallel):
        model = model.module
    return getattr(model, "_orig_mod", model)


def save_checkpoint(path: str, model: torch.nn.Module, optimizer, step: int, tokens: int, cfg, extra: dict | None = None):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    m = unwrap(model)
    payload = {
        "model": m.state_dict(),
        "model_config": config_to_dict(m.config),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "step": step,
        "tokens": tokens,
        "train_config": config_to_dict(cfg),
        "extra": extra or {},
    }
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: str, device: str = "cpu") -> dict:
    return torch.load(path, map_location=device, weights_only=False)


# --------------------------------------------------------------------------- logging
class RunLogger:
    def __init__(self, out_dir: str, cfg, use_wandb: bool = False, project: str = "mathlm", run_name: str = ""):
        os.makedirs(out_dir, exist_ok=True)
        self.path = os.path.join(out_dir, "log.jsonl")
        self.t0 = time.time()
        self.wandb = None
        with open(os.path.join(out_dir, "config.json"), "w") as f:
            json.dump(config_to_dict(cfg), f, indent=2)
        if use_wandb:
            try:
                import wandb

                self.wandb = wandb.init(project=project, name=run_name or os.path.basename(out_dir),
                                        config=config_to_dict(cfg), dir=out_dir)
            except Exception as e:  # wandb is optional
                print(f"[logger] wandb disabled: {e}")

    def log(self, record: dict, step: int | None = None, echo: bool = True):
        record = dict(record, time=round(time.time() - self.t0, 1))
        if step is not None:
            record["step"] = step
        with open(self.path, "a") as f:
            f.write(json.dumps(record) + "\n")
        if self.wandb is not None:
            self.wandb.log({k: v for k, v in record.items() if isinstance(v, (int, float))}, step=step)
        if echo:
            parts = [f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in record.items()]
            print(" ".join(parts), flush=True)
