#!/usr/bin/env python3
"""One line per run from its log.jsonl: speed, peak GPU memory, rank 0's time per micro-batch, and validation loss at the end and at the
slowest run's time. The times are reading a micro-batch, one that does not sync, and the step's last, which under DDP also averages the
gradients and waits for the other GPU.

    python scripts/summarize_runs.py 'out/arm_*'
"""
import glob
import json
import os
import statistics
import sys


def read(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def main(pattern):
    runs = {}
    for d in sorted(glob.glob(pattern)):
        p = os.path.join(d, "log.jsonl")
        if os.path.exists(p):
            runs[os.path.basename(d)] = read(p)
    if not runs:
        print(f"no log.jsonl under {pattern}")
        return
    vals = {n: [r for r in rs if "val/mean" in r] for n, rs in runs.items()}
    finished = [v[-1]["time"] for v in vals.values() if v]
    same_time = min(finished) if finished else None
    print(f"{'run':30s} {'tokens':>8s} {'tok/s':>8s} {'GPU GiB':>8s} {'data ms':>8s} {'batch ms':>8s} {'last ms':>8s} {'last loss':>9s} | val: fineweb_edu finemath mean | mean at {same_time or 0:.0f}s")
    for n, rs in runs.items():
        train = [r for r in rs if "tok_per_s" in r]
        if not train:
            print(f"{n:30s} no training steps logged")
            continue
        steady = train[2:] or train
        speed = statistics.median(r["tok_per_s"] for r in steady)
        gpu = max(r.get("gpu_gb", 0) for r in train)
        times = " ".join(f"{statistics.median(r.get(k, float('nan')) for r in steady):8.1f}" for k in ("data_ms", "batch_ms", "last_batch_ms"))
        line = f"{n:30s} {train[-1]['tokens'] / 1e9:7.3f}B {speed:8.0f} {gpu:8.2f} {times} {train[-1]['train/loss']:9.3f}"
        v = vals[n]
        if v:
            at = [r for r in v if r["time"] <= same_time]
            line += f" | {v[-1].get('val/fineweb_edu', float('nan')):.3f} {v[-1].get('val/finemath', float('nan')):.3f} {v[-1]['val/mean']:.3f}"
            line += f" | {at[-1]['val/mean']:.3f}" if at else " | -"
        print(line)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "out/*")
