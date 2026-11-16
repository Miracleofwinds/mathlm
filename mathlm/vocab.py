"""The student vocabulary: a subset of the Qwen3.8 tokenizer, built by data/build_vocab.py.

Student ids differ from the Qwen3.8 ("source") ids that the teachers and the admitted release use.
VocabMap converts between them:

    new_to_old[i]       source id of student token i (OPD reads the teacher's logits at these rows)
    old_to_new[j]       student id of source token j, or -1 if j was trimmed
    remap(source_ids)   student ids for data tokenized with the full tokenizer. A trimmed token is
                        split along its BPE merge tree into kept tokens, so the decoded text never
                        changes and nothing has to be re-tokenized.
"""
from __future__ import annotations

import json
import os

import numpy as np


class VocabMap:
    def __init__(self, tok_dir: str):
        with open(os.path.join(tok_dir, "vocab.json")) as f:
            self.info = json.load(f)
        self.new_to_old = np.asarray(self.info["kept_old_ids"], dtype=np.int64)
        self.old_to_new = np.full(int(self.info["source_size"]), -1, dtype=np.int32)
        self.old_to_new[self.new_to_old] = np.arange(len(self.new_to_old), dtype=np.int32)
        self._split: dict[int, list[int]] = {}
        self._parents: dict[int, tuple[int, int]] | None = None

    def __len__(self) -> int:
        return len(self.new_to_old)

    def _load_parents(self) -> dict[int, tuple[int, int]]:
        """source id -> the two source ids its BPE merge joins (from the source tokenizer.json)."""
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(self.info["source"], "tokenizer.json", revision=self.info["source_revision"])
        with open(path) as f:
            model = json.load(f)["model"]
        vocab = model["vocab"]
        parents: dict[int, tuple[int, int]] = {}
        for m in model["merges"]:
            a, b = m.split(" ", 1) if isinstance(m, str) else m
            parents.setdefault(vocab[a + b], (vocab[a], vocab[b]))
        return parents

    def split(self, old_id: int) -> list[int]:
        """Student ids that spell source token `old_id`: itself if kept, else its merge parents, recursively."""
        new = int(self.old_to_new[old_id])
        if new >= 0:
            return [new]
        if old_id not in self._split:
            if self._parents is None:
                self._parents = self._load_parents()
            a, b = self._parents[old_id]       # build_vocab keeps every token that has no parents
            self._split[old_id] = self.split(a) + self.split(b)
        return self._split[old_id]

    def remap(self, old: np.ndarray) -> np.ndarray:
        """Source ids -> student ids (uint32). Trimmed tokens expand into several ids."""
        new = self.old_to_new[old]
        miss = np.flatnonzero(new < 0)
        if miss.size == 0:
            return new.astype(np.uint32)
        parts, prev = [], 0
        for i in miss:
            parts.append(new[prev:i])
            parts.append(np.asarray(self.split(int(old[i])), dtype=np.int64))
            prev = i + 1
        parts.append(new[prev:])
        return np.concatenate(parts).astype(np.uint32)
