"""Where a training step's time goes on one GPU: by kind of module, forward and backward, on the real model and data.

    python -m mathlm.train.profile_step configs/pretrain_545m.yaml [--steps 6] [--set key=value ...]

Every hook waits for the GPU to finish, so a profiled step runs a little slower than a real one. The last lines give both speeds.
"""
from __future__ import annotations

import argparse
import importlib.util
import time
from collections import defaultdict

import torch

from ..data.loader import MixtureLoader
from ..losses import chunked_cross_entropy
from ..model import MLP, build_model
from ..model35 import FusedConv1d, GatedAttention, LinearAttention, RMSNorm35, RMSNormGated
from .common import autocast_ctx, configure_optimizer, load_config, pick_device, pick_dtype, set_seed
from .pretrain import PretrainConfig

KINDS = {MLP: "MLP", GatedAttention: "full attention", LinearAttention: "linear attention, the rest", RMSNorm35: "norms", RMSNormGated: "norms",
         torch.nn.Conv1d: "linear attention, conv", FusedConv1d: "linear attention, conv"}
ROWS = ["linear attention, kernel", "linear attention, conv", "linear attention, the rest", "full attention", "MLP", "norms"]


class Clock:
    """Charges elapsed time to whatever is on top of the stack, so a module's time leaves out the modules inside it."""

    def __init__(self, device: str):
        self.device, self.stack, self.seconds, self.mark = device, [], defaultdict(float), 0.0

    def now(self) -> float:
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        return time.perf_counter()

    def enter(self, name: str) -> None:
        t = self.now()
        if self.stack:
            self.seconds[self.stack[-1]] += t - self.mark
        self.stack.append(name)
        self.mark = t

    def leave(self) -> None:
        t = self.now()
        self.seconds[self.stack.pop()] += t - self.mark
        self.mark = t


def timed(clock: Clock, name: str, fn):
    def wrapper(*args, **kwargs):
        clock.enter(name)
        try:
            return fn(*args, **kwargs)
        finally:
            clock.leave()
    return wrapper


def add_hooks(model: torch.nn.Module, clock: Clock) -> list:
    handles = []
    for m in model.modules():
        kind = KINDS.get(type(m))
        if kind:
            handles += [m.register_forward_pre_hook(lambda _m, _a, k=kind: clock.enter(f"forward/{k}")),
                        m.register_forward_hook(lambda _m, _a, _o: clock.leave()),
                        m.register_full_backward_pre_hook(lambda _m, _g, k=kind: clock.enter(f"backward/{k}")),
                        m.register_full_backward_hook(lambda _m, _gi, _go: clock.leave())]
    return handles


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()
    cfg = load_config(PretrainConfig, args.config, args.set)
    device = pick_device(cfg.device)
    dtype = pick_dtype(cfg.dtype, device)
    set_seed(cfg.seed)
    if device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    model = build_model(cfg.model, cfg.model_overrides).to(device)
    optimizer = configure_optimizer(model, cfg.lr, cfg.weight_decay, (cfg.beta1, cfg.beta2), device)
    loader = MixtureLoader(cfg.data_dir, cfg.mixture, cfg.seq_len, cfg.micro_batch_size, split="train", seed=cfg.seed, device=device)
    tokens = cfg.micro_batch_size * cfg.seq_len
    clock = Clock(device)

    def step() -> None:
        clock.enter("data")
        x, y = loader.next_batch()
        clock.leave()
        clock.enter("forward/the rest")
        with autocast_ctx(device, dtype):
            h = model(x)
        clock.leave()
        clock.enter("forward/token table and loss")
        with autocast_ctx(device, dtype):
            loss_sum, _ = chunked_cross_entropy(h.reshape(-1, h.size(-1)), model.lm_head.weight, y.reshape(-1), chunk_size=cfg.loss_chunk,
                                                checkpointed=cfg.loss_checkpoint, fused=cfg.loss_fused)
        clock.leave()
        clock.enter("backward/the rest")
        (loss_sum / tokens).backward()
        clock.leave()
        clock.enter("clip and Adam")
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        clock.leave()

    for _ in range(2):                      # the first steps build Adam's state and compile any Triton kernels
        step()
    clock.seconds.clear()
    t0 = clock.now()
    for _ in range(args.steps):
        step()
    plain_step = (clock.now() - t0) / args.steps
    clock.seconds.clear()

    handles = add_hooks(model, clock)
    restore = []
    if model.config.precision.startswith("fla"):
        chunk = importlib.import_module("fla.ops.gated_delta_rule.chunk")
        restore.append((chunk, "chunk_gated_delta_rule_bwd", chunk.chunk_gated_delta_rule_bwd))
        chunk.chunk_gated_delta_rule_bwd = timed(clock, "backward/linear attention, kernel", chunk.chunk_gated_delta_rule_bwd)
    restore.append((LinearAttention, "_read", LinearAttention._read))
    LinearAttention._read = timed(clock, "forward/linear attention, kernel", LinearAttention._read)

    t0 = clock.now()
    for _ in range(args.steps):
        step()
    hooked_step = (clock.now() - t0) / args.steps
    for h in handles:
        h.remove()
    for obj, name, fn in restore:
        setattr(obj, name, fn)

    ms = lambda key: clock.seconds[key] / args.steps * 1e3
    print(f"\none micro-batch of {cfg.micro_batch_size} x {cfg.seq_len} tokens, mean of {args.steps}, in ms. Without fla, the kernel's backward is in \"linear attention, the rest\".")
    print(f"{'':30s} {'forward':>8s} {'backward':>9s} {'total':>8s} {'share':>6s}")
    share = lambda value: value / (hooked_step * 1e3) * 100
    for row in ROWS:
        f, b = ms(f"forward/{row}"), ms(f"backward/{row}")
        print(f"{row:30s} {f:8.1f} {b:9.1f} {f + b:8.1f} {share(f + b):5.1f}%")
    # Backward time outside the hooks is the token table, the loss and the residual adds. With loss_checkpoint, the loss recomputes its chunks there.
    # With loss_fused, all three passes over the token table and the softmax move into the forward column.
    f, b = ms("forward/token table and loss") + ms("forward/the rest"), ms("backward/the rest")
    print(f"{'token table, loss, residuals':30s} {f:8.1f} {b:9.1f} {f + b:8.1f} {share(f + b):5.1f}%")
    for row in ("data", "clip and Adam"):
        print(f"{row:30s} {'':8s} {'':9s} {ms(row):8.1f} {share(ms(row)):5.1f}%")
    mlp_params = sum(p.numel() for m in model.modules() if isinstance(m, MLP) for p in m.parameters())
    mlp_seconds = (ms("forward/MLP") + ms("backward/MLP")) / 1e3
    if mlp_seconds:
        print(f"\nMLP layers, the plainest dense work here: {6 * mlp_params * tokens / mlp_seconds / 1e12:.0f} TFLOPS by the 6N rule")
    print(f"speed: {tokens / plain_step:,.0f} tokens/s without hooks, {tokens / hooked_step:,.0f} with them")
    if device.startswith("cuda"):
        print(f"peak memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB, {torch.cuda.get_device_name()}")


if __name__ == "__main__":
    main()
