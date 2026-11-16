"""Tell a generation stuck repeating itself from one that is merely long, so that a run with no limit on new tokens can stop
the first kind early and leave the second alone.

A tail is a loop when few of its 8-grams of tokens are distinct: a block of p tokens repeated over a window of w tokens
has about p distinct 8-grams, ordinary text about w. A check looks at the last 1,024 tokens and, once there are that many,
the last 4,096 (loops of up to about 1,000 tokens), and finds a loop when distinct 8-grams are at most a quarter of them.

Measured 2026-11-12 with the Qwen3.5 tokenizer on 22,534 of the 4B teacher's solutions (temperature 0.7: finished ones of
at least 512 tokens and those cut at 1,024): over the last 512 and 1,024 tokens the share of distinct 8-grams was never
below 0.50 (0.1st percentile 0.62-0.64), so 0.25 leaves a wide margin. Over the 878 outputs of the step 1 and step 2
students that ran to the evaluation limit, it was below 0.25 for 77% (median 0.13): the verbatim loops.

`enumerating` is the same test with every token that holds a digit made one token, which also finds counting runs such
as "If n = 25, ... If n = 26, ..." (78% of those student outputs). Teacher solutions come closer to it (lowest 0.32 over
1,024 tokens), and a long case-by-case solution is not wrong, so it is recorded, never acted on.
"""
from __future__ import annotations

import numpy as np

NGRAM = 8
WINDOWS = (1024, 4096)
MAX_DISTINCT = 0.25
EVERY = 512          # tokens between two checks of a running generation
HITS = 2             # checks in a row that find a loop before a generation is stopped
ENUM_NGRAM = 16
ENUM_WINDOW = 1024

_POWERS = np.array([pow(0x9E3779B97F4A7C15, k, 1 << 64) for k in range(max(NGRAM, ENUM_NGRAM))], dtype=np.uint64)


def distinct_share(ids, window: int, n: int = NGRAM, mask: np.ndarray | None = None) -> float:
    """The share of distinct n-grams among the n-grams of the last `window` tokens (1.0 when there are none). With
    `mask` (a boolean array over token ids), every masked token counts as one and the same token."""
    t = np.asarray(ids[-window:], dtype=np.int64)
    if mask is not None:
        t = np.where(mask[np.minimum(t, mask.size - 1)], -1, t)
    m = t.size - n + 1
    if m <= 0:
        return 1.0
    grams = np.lib.stride_tricks.sliding_window_view(t.astype(np.uint64), n)
    hashes = grams @ _POWERS[:n]                    # a 64-bit polynomial hash of each n-gram; wraps around on overflow
    return np.unique(hashes).size / m


def looping(ids) -> bool:
    """The tail of `ids` repeats itself verbatim, over the last 1,024 tokens or the last 4,096."""
    return any(len(ids) >= w and distinct_share(ids, w) <= MAX_DISTINCT for w in WINDOWS)


def enumerating(ids, digit_mask: np.ndarray) -> bool:
    """The tail repeats itself once numbers are ignored: a loop, or a count that goes on line by line."""
    return len(ids) >= ENUM_WINDOW and distinct_share(ids, ENUM_WINDOW, ENUM_NGRAM, digit_mask) <= MAX_DISTINCT


def digit_tokens(tok, size: int = 0) -> np.ndarray:
    """A boolean array over token ids (at least `size` long, for ids past the tokenizer's) of the tokens with a digit."""
    mask = np.zeros(max(len(tok), size) + 1, dtype=bool)
    for i, piece in enumerate(tok.convert_ids_to_tokens(list(range(len(tok))))):
        if piece and any(ch.isdigit() for ch in piece):
            mask[i] = True
    return mask


class Guard:
    """Follows one running generation: `step(ids)` after new tokens says whether to stop it now. `loop_at` is the length
    at which the first loop was seen (whether or not it went on), `enum_at` the same for `enumerating`."""

    def __init__(self, digit_mask: np.ndarray | None, start: int = 0):
        self.mask = digit_mask
        self.next_check = max(min(WINDOWS), start)
        self.hits = 0
        self.loop_at: int | None = None
        self.enum_at: int | None = None

    def step(self, ids) -> bool:
        if len(ids) < self.next_check:
            return False
        self.next_check = len(ids) + EVERY
        if looping(ids):
            self.hits += 1
            self.loop_at = self.loop_at or len(ids)
        else:
            self.hits = 0
        if self.enum_at is None and self.mask is not None and enumerating(ids, self.mask):
            self.enum_at = len(ids)
        return self.hits >= HITS
