"""Mixture sampler over the uint32 shards written by prepare_pretrain.py and repack_shards.py.

Each pool is cut into non-overlapping windows of seq_len + 1 tokens, read in shuffled order, so a pass reads every window once. Sampling
with replacement would leave 37% of a pool unread after the same number of tokens. The next pass shifts the windows and shuffles again.
Each sequence in a batch picks its pool according to `mixture`, so pools weighted by their size run out together.

Processes share the random stream that picks pools and take turns through each pool's order, so no two read the same window. A checkpoint
needs only that stream and how far each pool has got, which makes a resume exact, also on another process count.
Document boundaries are not masked in attention (nanoGPT convention); EOS tokens separate docs.
"""
from __future__ import annotations

import glob
import json
import os
import time
import zlib

import numpy as np
import torch


class Source:
    def __init__(self, src_dir: str, split: str, seq_len: int, seed: int = 0):
        with open(os.path.join(src_dir, "meta.json")) as f:
            self.meta = json.load(f)
        files = [os.path.join(src_dir, "val.bin")] if split == "val" else sorted(glob.glob(os.path.join(src_dir, "train_*.bin")))
        files = [p for p in files if os.path.exists(p)]
        self.shards = [np.memmap(p, dtype=np.uint32, mode="r") for p in files]
        self.shards = [s for s in self.shards if len(s) > seq_len + 1]
        if not self.shards:
            raise FileNotFoundError(f"no usable {split} shards (> {seq_len + 1} tokens) in {src_dir}")
        self.lengths = np.array([len(s) for s in self.shards], dtype=np.int64)
        self.seq_len = seq_len
        self.tokens = int(self.lengths.sum())
        self.seed = seed
        self.key = zlib.crc32(os.path.basename(os.path.normpath(src_dir)).encode())     # a pool's order does not depend on the other pools
        self.start_pass(0)

    def start_pass(self, number: int) -> None:
        """Shift each shard's windows at random and shuffle them all. The same number gives the same pass in every process."""
        rng = np.random.default_rng([self.seed, self.key, number])
        T = self.seq_len
        self.phase = rng.integers(0, np.minimum(T, self.lengths - T))                   # leaves room for at least one window
        self.first = np.concatenate([[0], np.cumsum((self.lengths - self.phase - 1) // T)])     # the number of each shard's first window
        self.order = rng.permutation(int(self.first[-1]))
        self.pass_number, self.consumed = number, 0

    def read(self, n: int, rank: int = 0, world: int = 1) -> np.ndarray:
        """The next n windows for this process. Every process must ask for the same n."""
        out = np.empty((n, self.seq_len + 1), dtype=np.int64)
        for i in range(n):
            if self.consumed + world > self.order.size:        # too few left for every process to get one
                self.start_pass(self.pass_number + 1)
            window = int(self.order[(self.consumed + rank) % self.order.size])
            s = int(np.searchsorted(self.first, window, side="right")) - 1
            off = int(self.phase[s]) + (window - int(self.first[s])) * self.seq_len
            out[i] = self.shards[s][off:off + self.seq_len + 1]
            self.consumed += world
        return out


class MixtureLoader:
    def __init__(self, data_dir: str, mixture: dict[str, float], seq_len: int, batch_size: int,
                 split: str = "train", seed: int = 0, device: str = "cpu", rank: int = 0, world: int = 1):
        names = list(mixture)
        weights = np.array([float(mixture[n]) for n in names], dtype=np.float64)
        assert (weights >= 0).all() and weights.sum() > 0, "mixture weights must be non-negative and not all zero"
        self.names = names
        self.probs = weights / weights.sum()
        self.sources = {n: Source(os.path.join(data_dir, n), split, seq_len, seed) for n in names}
        self.seq_len, self.batch_size, self.device = seq_len, batch_size, device
        self.seed, self.rank, self.world = seed, rank, world
        self.rng = np.random.default_rng(seed)

    def describe(self) -> str:
        return ", ".join(f"{n}: {self.sources[n].tokens/1e6:.0f}M tok @ {p:.4g}" for n, p in zip(self.names, self.probs))

    def preread(self) -> tuple[float, float]:
        """Read every shard in use once, so the OS holds it in memory, and return (GiB, seconds). The sampler reads 3 pages per 2048-token
        sequence in random order. On a network file system each one is a round trip with nothing read ahead, and only the pages touched get
        cached, so without this a run stays slow all the way: on NSCC's scratch 12.5 ms a page, 44% of a step on one A100 at 12 x 1024
        (2026-11-06). A sequential read of everything takes a fraction of that. Processes on a node share the cache. Scratch's cache does not last
        (data_ms rose 16-30 minutes in, 2026-11-07), so scripts/nscc_pretrain.pbs trains from a copy in /dev/shm and uses this only if the copy fails."""
        start, size = time.perf_counter(), 0
        buffer = bytearray(1 << 24)
        for name, p in zip(self.names, self.probs):
            if p > 0:
                for shard in self.sources[name].shards:
                    with open(shard.filename, "rb", buffering=0) as f:
                        while n := f.readinto(buffer):
                            size += n
        return size / 2**30, time.perf_counter() - start

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        counts = self.rng.multinomial(self.batch_size, self.probs)
        chunks = [self.sources[n].read(int(c), self.rank, self.world) for n, c in zip(self.names, counts) if c > 0]
        arr = np.concatenate(chunks, axis=0)
        self.rng.shuffle(arr, axis=0)
        t = torch.from_numpy(arr)
        if self.device.startswith("cuda"):
            t = t.pin_memory().to(self.device, non_blocking=True)
        else:
            t = t.to(self.device)
        return t[:, :-1], t[:, 1:]

    def state_dict(self) -> dict:
        return {"seed": self.seed, "rng": self.rng.bit_generator.state,
                "sources": {n: {"pass": s.pass_number, "consumed": s.consumed} for n, s in self.sources.items()}}

    def load_state_dict(self, state: dict) -> None:
        self.seed = state["seed"]
        self.rng.bit_generator.state = state["rng"]
        for name, source in self.sources.items():
            saved = state["sources"].get(name, {"pass": 0, "consumed": 0})      # a pool new to the mixture starts at its beginning
            source.seed = self.seed
            source.start_pass(saved["pass"])
            source.consumed = saved["consumed"]
