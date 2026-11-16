"""The step judge of the RL run (mathlm/train/rl.py): a solution is cut into steps, and a Qwen3.5 model (Qwen3.5-9B in the
run) gives each step the probability that it is correct, in one forward pass with no generation.

The judge reads a rubric, the problem, its reference answer and the numbered steps, and its answer is written for it: after the
assistant header with thinking off ("<think>\\n\\n</think>\\n\\n"), "Step 1: correct", one line per step. At each " correct" we
read the judge's probability of " correct" against " incorrect" (one token each in the Qwen3.5 tokenizer). The rubric counts
a step that repeats earlier text without progress as incorrect, so the students' loops are caught, and a step that states an
answer other than the reference one. Each earlier step's label is "correct" whatever the judge thinks of it: what we use is
the first step it doubts.

The judge runs in this repo's model35 with the fla_fused kernel and bf16 weights (score_teacher.load_teacher), and only the
hidden states at the label positions go through the two lm_head rows.

Steps are the solution's paragraphs (split at blank lines), with a header-only paragraph ("**Step 1: ...**") joined to the
one after it and a paragraph shorter than min_chars joined to the one before; past max_steps, neighbours are merged in pairs.
token_starts maps a step's first character back to the student's sampled tokens, so the trainer can tell which tokens come
from the first doubted step on.
"""
from __future__ import annotations

import bisect
import re
from dataclasses import dataclass

import torch

RUBRIC = ("Below are a math problem, its reference answer, and a student's solution split into numbered steps. Judge every "
          "step. A step is correct if its calculations and reasoning are right, given the steps before it. A step is "
          "incorrect if it has a calculation error, a false or unjustified claim, or a misreading of the problem, or if it "
          "repeats earlier steps without making progress. A step that states a final answer different from the reference "
          "answer is incorrect.")
ASK = 'Reply with one line per step: "Step k: correct" or "Step k: incorrect".'
HEAD = "<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
HEADER = re.compile(r"^(\*\*[^*\n]{1,100}\*\*:?|#{1,6} [^\n]{1,100})$")
BLANK = re.compile(r"\n[ \t]*\n\s*")


# --------------------------------------------------------------------------- steps
def split_steps(text: str, max_steps: int = 24, min_chars: int = 20) -> list[tuple[int, int]]:
    """Character spans (start, end) of the steps of `text`, in order, covering every non-blank paragraph."""
    spans, start = [], 0
    for m in list(BLANK.finditer(text)) + [None]:
        end = m.start() if m else len(text)
        seg = text[start:end]
        if seg.strip():
            s = start + len(seg) - len(seg.lstrip())
            spans.append([s, start + len(seg.rstrip())])
        if m:
            start = m.end()
    joined = []                                        # a header goes with the paragraph after it
    for i, (s, e) in enumerate(spans):
        if joined and joined[-1][2]:
            joined[-1][1], joined[-1][2] = e, bool(HEADER.match(text[s:e].strip())) and i < len(spans) - 1
            continue
        joined.append([s, e, bool(HEADER.match(text[s:e].strip())) and i < len(spans) - 1])
    out = []                                           # a scrap goes with the paragraph before it
    for s, e, _ in joined:
        if out and len(text[s:e].strip()) < min_chars:
            out[-1][1] = e
        else:
            out.append([s, e])
    while len(out) > max_steps:
        out = [[out[i][0], out[min(i + 1, len(out) - 1)][1]] for i in range(0, len(out), 2)]
    return [(s, e) for s, e in out]


def bytes_to_unicode() -> dict[int, str]:
    """GPT-2's byte-level alphabet: the printable character that stands for each byte in a byte-level BPE token."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


class TokenBytes:
    """How many bytes of text each token of a byte-level BPE tokenizer stands for (special tokens: none)."""

    def __init__(self, tok):
        dec = {c: b for b, c in bytes_to_unicode().items()}
        special = set(tok.all_special_ids) | {i for i, t in tok.added_tokens_decoder.items() if t.special}
        self.n = []
        for i, t in enumerate(tok.convert_ids_to_tokens(list(range(len(tok))))):
            if i in special or t is None:
                self.n.append(0)
            elif all(c in dec for c in t):
                self.n.append(len(t))
            else:                                      # an added token that is not byte-level: its text as is
                self.n.append(len(tok.decode([i]).encode("utf-8")))

    def starts(self, ids) -> list[int]:
        """Byte offset at which each token's text starts."""
        out, at = [], 0
        for i in ids:
            out.append(at)
            at += self.n[i] if 0 <= i < len(self.n) else 0
        return out


def token_at(byte_starts: list[int], text: str, char: int) -> int:
    """Index of the token whose text holds character `char` of `text` (the tokens' decoded text)."""
    b = len(text[:char].encode("utf-8"))
    return max(0, bisect.bisect_right(byte_starts, b) - 1)


# --------------------------------------------------------------------------- the judge
@dataclass
class Judged:
    ids: list[int]          # the judge's input
    label_pos: list[int]    # positions whose next token is a step's label


def encode_judge(tok, problem: str, answer: str, steps: list[str], correct_id: int) -> Judged:
    """The judge's tokens: the prompt tokenized whole, then each label line in pieces, so every label is one known token."""
    body = "\n\n".join(f"Step {k}: {s.strip()}" for k, s in enumerate(steps, 1))
    user = f"{RUBRIC}\n\nProblem: {problem.strip()}\nReference answer: {answer}\n\nSolution:\n{body}\n\n{ASK}"
    ids = tok(HEAD.format(user=user), add_special_tokens=False).input_ids
    newline = tok("\n", add_special_tokens=False).input_ids
    pos = []
    for k in range(1, len(steps) + 1):
        ids += tok(f"Step {k}:", add_special_tokens=False).input_ids
        pos.append(len(ids) - 1)
        ids += [correct_id] + newline
    return Judged(ids, pos)


class StepJudge:
    def __init__(self, path: str, device: str, batch_tokens: int = 65_536):
        from transformers import AutoTokenizer

        from ..data.score_teacher import load_teacher

        self.tok = AutoTokenizer.from_pretrained(path)
        self.correct, self.incorrect = (self.tok.convert_tokens_to_ids(t) for t in ("Ġcorrect", "Ġincorrect"))
        for t, i in (("correct", self.correct), ("incorrect", self.incorrect)):
            if i is None or i == self.tok.unk_token_id or self.tok(f" {t}", add_special_tokens=False).input_ids != [i]:
                raise SystemExit(f'the judge tokenizer has no single token for " {t}"')
        self.model, w = load_teacher(path, "own", device)
        self.w2 = w[[self.correct, self.incorrect]].clone()      # [2, H], fp32
        del w
        self.device, self.batch_tokens = device, batch_tokens
        self.pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.correct

    @torch.no_grad()
    def score(self, items: list[tuple[str, str, list[str]]]) -> tuple[list[list[float]], int]:
        """(for each (problem, answer, steps), the probability that each step is correct; the judge tokens read)."""
        from ..data.score_teacher import batches_by_tokens

        enc = [encode_judge(self.tok, p, a, s, self.correct) for p, a, s in items]
        out: list[list[float]] = [[] for _ in enc]
        for b in batches_by_tokens([len(e.ids) for e in enc], self.batch_tokens):
            x = torch.full((len(b), max(len(enc[i].ids) for i in b)), self.pad, dtype=torch.long)
            rows, cols = [], []
            for j, i in enumerate(b):
                x[j, :len(enc[i].ids)] = torch.tensor(enc[i].ids)
                rows += [j] * len(enc[i].label_pos)
                cols += enc[i].label_pos
            with torch.inference_mode():
                h = self.model(x.to(self.device))
                hs = h[torch.tensor(rows, device=self.device), torch.tensor(cols, device=self.device)].float()
                del h
                p = torch.softmax(hs @ self.w2.T, dim=-1)[:, 0].tolist()
            k = 0
            for i in b:
                n = len(enc[i].label_pos)
                out[i] = p[k:k + n]
                k += n
        return out, sum(len(e.ids) for e in enc)
