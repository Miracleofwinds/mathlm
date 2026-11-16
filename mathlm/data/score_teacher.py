"""Score teacher solutions for offline distillation: for every completion token of a training row, the teacher's next-token
distribution in the student's vocabulary, stored sparsely, for loss study 1a (arm C: top-20 plus the rest; arm E: random
draws; arm A needs none of it).

    python -m mathlm.data.score_teacher --solutions data/stage1/qwen35_4b/out/shard_*.jsonl.gz \\
        --exclude-ids data/pool/dev.jsonl --out-dir data/stage1/qwen35_4b/scores/train
    python -m mathlm.data.score_teacher --solutions data/stage1/qwen35_4b/out/shard_00000.jsonl.gz \\
        --only-ids data/pool/dev.jsonl --out-dir data/stage1/qwen35_4b/scores/dev

Rows are gen_corpus's ({id, sample, problem, solution, answer, source, correct, finish}): correct solutions that were not cut
at the token limit, at most --per-problem per problem, in file order. Rows without those fields count as correct and uncut.
--all-rows keeps the wrong and the cut ones too: a student's own samples, scored for on-policy distillation, where the
teacher's distributions after the student's mistakes are the point.

Positions. A row trains on its completion, `solution<|im_end|>\\n`, tokenized exactly as train/sft.py does it with the student
tokenizer; a cut solution (finish "length") never wrote its end, so its completion is the solution alone. The teacher reads the prompt it generated from (its own chat template with thinking off and our \\boxed{}
instruction, built as in gen_corpus) and then the same completion in its own tokenization. The two are lined up by byte
offset: a student token that starts where a teacher token starts, and ends within it, is predicted from the teacher's
distribution at that teacher token. Two kinds of student tokens have no teacher position, and their target is the token itself
(a hard label, the same in every arm):
  - the second and later pieces of a teacher token outside the student vocab, which the student spells in several tokens;
  - the newline after <|im_end|>, which the teacher never wrote.

Vocabulary. The teacher's distribution is over 248k tokens, the student's over 101,702. The probability of a teacher token
outside the student vocab goes to the first student token of its spelling (the merge-tree split of mathlm/vocab.py): that is
the token the student starts the same text with, so the result is exactly the distribution of the student's next token.
Tokens with no spelling (special tokens the student lacks, padding rows past the tokenizer) are left out and the rest
renormalized; their mass is reported and should be about 0. The target is the teacher at temperature 1.

Stored per position, entry j being the target for the student's completion token j:
  C   the TOP_K=20 most probable student tokens with their log-probabilities, and the log of the mass left over (summed over
      the other tokens, not 1 minus the top, so it stays exact when it is tiny);
  E   DRAWS=256 draws with replacement from the distribution, as the distinct tokens drawn, how often each was drawn and its
      exact log-probability. Counts / 256 is the unbiased target; the exact probabilities allow a renormalized (Gemma-style)
      variant without rescoring, and fewer draws can be simulated by subsampling the counts;
  and for analysis the teacher's log-probability of the actual token, the entropy, and the mass folded in from tokens outside
  the student vocab. A hard-label position stores a one-hot target in the same arrays (top_ids [token, -1, ...], top_logp
  [0, -inf, ...], log_rest -inf, one draw of the token, counted 256) with NaN analysis fields, so a loss that reads C or E
  needs no special case; `hard` marks these positions.

Output: --out-dir/part_XXXXX/ holds rows.jsonl.gz (the rows, each with n, its completion length in student tokens, and the
offsets pos and draw of its first entries) and one .npy per array (TeacherTargets reads them, memory-mapped); then
part_XXXXX.done holds the part's statistics. Parts of --rows-per-part rows are split across workers as in gen_corpus
(--worker i of --num-workers k, one per GPU), and a run started again with the same arguments skips the parts that are done.

The teacher runs in this repo's model35 on CUDA (fla_fused, as in training) and in transformers elsewhere (--backend). Logits
are computed in fp32 from the bf16 hidden states; on CUDA in TF32, which is exact for bf16 inputs.
"""
from __future__ import annotations

import argparse
import glob
import gzip
import hashlib
import json
import os
import shutil
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from ..chat import format_example, was_cut
from ..train.common import pick_device
from ..vocab import VocabMap
from .gen_teacher_solutions import build_chat_prompts

TOP_K = 20
DRAWS = 256
POS_ARRAYS = ("ids", "hard", "top_ids", "top_logp", "log_rest", "tgt_logp", "entropy", "oov", "n_draw")
DRAW_ARRAYS = ("draw_ids", "draw_cnt", "draw_logp")


# --------------------------------------------------------------------------- rows
def read_rows(path: str) -> list[dict]:
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        return [json.loads(line) for line in f if line.strip()]


def read_ids(path: str) -> set[str]:
    return {r["id"] for r in read_rows(path)}


def select_rows(paths: list[str], only_ids: set[str] | None = None, exclude_ids: set[str] | None = None,
                per_problem: int = 1, limit: int = 0, all_rows: bool = False) -> list[dict]:
    """The rows to score, in file order: correct and uncut ones, or with all_rows every one (a student's own samples)."""
    out, taken = [], {}
    for path in paths:
        for r in read_rows(path):
            if not all_rows and (not r.get("correct", True) or was_cut(r)):
                continue
            rid = r.get("id") or hashlib.sha1(r["problem"].encode()).hexdigest()[:16]
            if (only_ids is not None and rid not in only_ids) or (exclude_ids is not None and rid in exclude_ids):
                continue
            if per_problem and taken.get(rid, 0) >= per_problem:
                continue
            taken[rid] = taken.get(rid, 0) + 1
            out.append({**r, "id": rid, "sample": r.get("sample", 0)})
            if limit and len(out) >= limit:
                return out
    return out


def rows_sha(rows: list[dict]) -> str:
    return hashlib.sha1("\n".join(f"{r['id']}:{r.get('sample', 0)}" for r in rows).encode()).hexdigest()


# --------------------------------------------------------------------------- vocabularies
def _byte_level_chars() -> set[str]:
    """The 256 characters byte-level BPE writes the 256 bytes as (GPT-2's bytes_to_unicode)."""
    printable = [*range(ord("!"), ord("~") + 1), *range(ord("¡"), ord("¬") + 1), *range(ord("®"), ord("ÿ") + 1)]
    return {chr(b) for b in printable} | {chr(256 + i) for i in range(256 - len(printable))}


def token_bytes(tok, size: int) -> np.ndarray:
    """How many bytes of text each id stands for: one per character of a byte-level token, the UTF-8 length of an added
    token's text, 0 for ids past the tokenizer (padding rows of the embedding)."""
    chars = _byte_level_chars()
    added = {i: t.content for i, t in tok.added_tokens_decoder.items()}
    out = np.zeros(size, dtype=np.int64)
    for i, s in enumerate(tok.convert_ids_to_tokens(list(range(len(tok))))):
        if i in added:
            out[i] = len(added[i].encode())
        else:
            assert set(s) <= chars, f"token {i} ({s!r}) is not byte-level"
            out[i] = len(s)
    return out


def fold_map(vmap: VocabMap, n_tokens: int, size: int) -> np.ndarray:
    """For each teacher id, the student id of the first token of its student spelling: itself if kept, else the first piece
    of its merge-tree split. -1 for ids with no spelling: added tokens the student lacks, and ids past the tokenizer."""
    fold = np.full(size, -1, dtype=np.int64)
    fold[vmap.new_to_old] = np.arange(len(vmap))
    if vmap._parents is None:
        vmap._parents = vmap._load_parents()
    for old in np.flatnonzero(fold[:n_tokens] < 0):
        if int(old) in vmap._parents:
            fold[old] = vmap.split(int(old))[0]
    return fold


@dataclass
class Encoded:
    row: dict
    teacher_ids: np.ndarray     # teacher prompt + completion, in teacher ids
    ids: np.ndarray             # the completion in student ids: the targets
    tpos: np.ndarray            # per target, the teacher position whose next-token distribution predicts it; -1: hard label
    inner: int                  # hard labels for later pieces of a teacher token
    cross: int                  # hard labels for tokens that run past the teacher token they start with (should be 0)


class Aligner:
    """Teacher and student token sequences of rows, lined up by byte offset."""

    def __init__(self, teacher_tok, student_tok, vmap: VocabMap, teacher_vocab_size: int):
        self.teacher_tok, self.student_tok, self.vmap = teacher_tok, student_tok, vmap
        nbytes = token_bytes(teacher_tok, teacher_vocab_size)
        self.t_bytes, self.s_bytes = nbytes, nbytes[vmap.new_to_old]
        self.fold = fold_map(vmap, len(teacher_tok), teacher_vocab_size)

    def encode(self, rows: list[dict]) -> tuple[list[Encoded], int]:
        """(encoded rows, rows dropped because the two tokenizations do not spell the same bytes; should be 0)."""
        prompts = build_chat_prompts(self.teacher_tok, [r["problem"] for r in rows])
        ends = [not was_cut(r) for r in rows]
        completions = [format_example(r["problem"], r["solution"], ends=e)[1] for r, e in zip(rows, ends)]
        t_prompt = self.teacher_tok(prompts, add_special_tokens=False)["input_ids"]
        t_comp = self.teacher_tok(completions, add_special_tokens=False)["input_ids"]
        s_comp = self.student_tok(completions, add_special_tokens=False)["input_ids"]
        out, dropped = [], 0
        for r, e, tp, tc, sc in zip(rows, ends, t_prompt, t_comp, s_comp):
            tc, sc = np.asarray(tc, dtype=np.int64), np.asarray(sc, dtype=np.int64)
            if len(sc) == 0:
                dropped += 1
                continue
            t_end, s_end = np.cumsum(self.t_bytes[tc]), np.cumsum(self.s_bytes[sc])
            if t_end[-1] != s_end[-1]:
                dropped += 1
                continue
            t_start, s_start = t_end - self.t_bytes[tc], s_end - self.s_bytes[sc]
            k = np.minimum(np.searchsorted(t_start, s_start), len(tc) - 1)
            at_start = t_start[k] == s_start
            within = s_end <= t_end[k]
            aligned = at_start & within
            core = len(sc) - 1 if e else len(sc)        # the targets before the newline after <|im_end|>, if there is one
            aligned[core:] = False
            tpos = np.where(aligned, len(tp) + k - 1, -1)
            out.append(Encoded(r, np.concatenate([np.asarray(tp, dtype=np.int64), tc]), sc, tpos,
                               int((~at_start[:core]).sum()), int((at_start & ~within)[:core].sum())))
        return out, dropped


# --------------------------------------------------------------------------- teacher
def load_teacher(path: str, backend: str, device: str):
    """(forward: ids [B, T] -> final hidden states [B, T, H] in bf16, the lm_head in fp32 on the device)."""
    from transformers import AutoModelForCausalLM

    hf = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16)
    if backend == "hf":
        hf = hf.to(device).eval()
        return (lambda ids: hf.model(input_ids=ids).last_hidden_state), hf.lm_head.weight.detach().float()
    from ..model import rope_cos_sin
    from ..model35 import CausalLM35, Model35Config

    cfg = Model35Config.from_hf_config(hf.config, "fla_fused" if device.startswith("cuda") else "bf16")
    cfg.max_position_embeddings = min(cfg.max_position_embeddings, 32_768)     # only sizes the RoPE tables
    with torch.device("meta"):
        model = CausalLM35(cfg)
    model.load_state_dict(hf.state_dict(), strict=True, assign=True)          # the same tensors, bf16: no copy
    cos, sin = rope_cos_sin(cfg.max_position_embeddings, int(cfg.head_dim * cfg.partial_rotary_factor), cfg.rope_theta,
                            device="cpu")
    model.model.rope_cos, model.model.rope_sin = cos, sin
    del hf
    model = model.to(device).eval()
    return model, model.lm_head.weight.detach().float()


def fold_tensors(fold: np.ndarray, new_to_old: np.ndarray, device: str) -> dict[str, torch.Tensor]:
    """Index tensors for distill_targets: the teacher ids of the student tokens (in student id order), the other teacher ids
    that are folded into a student token and the student tokens they go to, and the ids left out."""
    kept = np.zeros(len(fold), dtype=bool)
    kept[new_to_old] = True
    trim_src = np.flatnonzero((fold >= 0) & ~kept)
    t = lambda a: torch.as_tensor(a, device=device)
    return {"kept_src": t(np.asarray(new_to_old, dtype=np.int64)), "trim_src": t(trim_src), "trim_dst": t(fold[trim_src]),
            "left_out": t(fold < 0)}


@torch.no_grad()
def distill_targets(h: torch.Tensor, w: torch.Tensor, maps: dict[str, torch.Tensor], actual: torch.Tensor, top_k: int,
                    draws: int, gen: torch.Generator) -> dict[str, np.ndarray]:
    """The targets at n aligned positions, from the teacher's final hidden states h [n, H] and its lm_head w [V, H] in fp32;
    `actual` [n] are the student's tokens there."""
    logits = F.linear(h.float(), w)
    lse_all = torch.logsumexp(logits, -1, keepdim=True)
    logits.masked_fill_(maps["left_out"], float("-inf"))
    lse = torch.logsumexp(logits, -1, keepdim=True)
    p = logits.sub_(lse).exp_()                                         # the teacher's distribution over its own vocab
    folded = p[:, maps["trim_src"]]
    ps = p[:, maps["kept_src"]]                                         # over the student vocab, in student id order
    del p, logits
    ps.index_add_(1, maps["trim_dst"], folded)
    oov = folded.sum(-1)
    del folded
    top_p, top_ids = ps.topk(top_k, -1)
    rest = ps.scatter(1, top_ids, 0.0).sum(-1)
    entropy = -torch.special.xlogy(ps, ps).sum(-1)
    tgt = ps.gather(1, actual[:, None]).squeeze(1)
    d = torch.multinomial(ps, draws, replacement=True, generator=gen).sort(-1).values     # [n, D]
    first = torch.ones_like(d, dtype=torch.bool)
    first[:, 1:] = d[:, 1:] != d[:, :-1]
    col = torch.arange(draws, device=d.device).expand_as(d)[first]
    row = torch.arange(d.shape[0], device=d.device)[:, None].expand_as(d)[first]
    nxt = torch.full_like(col, draws)
    nxt[:-1] = torch.where(row[1:] == row[:-1], col[1:], nxt[:-1])
    draw_ids = d[first]
    out = {"top_ids": top_ids.int(), "top_logp": top_p.log().half(), "log_rest": rest.log(), "tgt_logp": tgt.log(),
           "entropy": entropy.half(), "oov": oov, "excluded": -torch.expm1(lse - lse_all).squeeze(1),
           "n_draw": first.sum(-1).int(), "draw_ids": draw_ids.int(), "draw_cnt": (nxt - col).int(),
           "draw_logp": ps[row, draw_ids].log().half()}
    return {k: v.cpu().numpy() for k, v in out.items()}


# --------------------------------------------------------------------------- one part
def batches_by_tokens(lengths: list[int], budget: int) -> list[list[int]]:
    """Indices sorted by length, cut into batches of at most `budget` padded tokens (a longer row goes alone)."""
    out, cur = [], []
    for i in sorted(range(len(lengths)), key=lambda i: lengths[i]):
        if cur and (len(cur) + 1) * lengths[i] > budget:
            out.append(cur)
            cur = []
        cur.append(i)
    return out + [cur] if cur else out


def score_part(encs: list[Encoded], forward, w: torch.Tensor, maps: dict[str, torch.Tensor], device: str, batch_tokens: int,
               chunk: int, top_k: int, draws: int, gen: torch.Generator, pad_id: int, label: str = ""):
    """(arrays, row offsets, statistics) for the encoded rows of one part. Rows are right-padded with no mask, which is exact:
    the teacher is causal, so padding after a row cannot reach it."""
    pos_off = np.zeros(len(encs) + 1, dtype=np.int64)
    pos_off[1:] = np.cumsum([len(e.ids) for e in encs])
    P = int(pos_off[-1])
    ids = np.concatenate([e.ids for e in encs]).astype(np.int32)
    hard = np.concatenate([e.tpos < 0 for e in encs])
    a = {"ids": ids, "hard": hard.astype(np.uint8),
         "top_ids": np.full((P, top_k), -1, dtype=np.int32), "top_logp": np.full((P, top_k), -np.inf, dtype=np.float16),
         "log_rest": np.full(P, -np.inf, dtype=np.float32), "tgt_logp": np.full(P, np.nan, dtype=np.float32),
         "entropy": np.full(P, np.nan, dtype=np.float16), "oov": np.full(P, np.nan, dtype=np.float32),
         "n_draw": np.ones(P, dtype=np.uint16)}
    a["top_ids"][:, 0] = ids                           # hard labels: one-hot; aligned positions are overwritten below
    a["top_logp"][:, 0] = 0.0
    drawn, excluded = [], 0.0
    lengths = [len(e.teacher_ids) for e in encs]
    t0 = last = time.time()
    done_tok = 0
    for b in batches_by_tokens(lengths, batch_tokens):
        x = np.full((len(b), max(lengths[i] for i in b)), pad_id, dtype=np.int64)
        rows, cols, gps = [], [], []
        for j, i in enumerate(b):
            e = encs[i]
            x[j, :len(e.teacher_ids)] = e.teacher_ids
            sel = np.flatnonzero(e.tpos >= 0)
            rows.append(np.full(len(sel), j))
            cols.append(e.tpos[sel])
            gps.append(pos_off[i] + sel)
        rows, cols, gps = np.concatenate(rows), np.concatenate(cols), np.concatenate(gps)
        with torch.inference_mode():
            h = forward(torch.from_numpy(x).to(device))
            hs = h[torch.from_numpy(rows).to(device), torch.from_numpy(cols).to(device)]
            del h
            act = torch.from_numpy(ids[gps].astype(np.int64)).to(device)
            for c in range(0, len(gps), chunk):
                t = distill_targets(hs[c:c + chunk], w, maps, act[c:c + chunk], top_k, draws, gen)
                g = gps[c:c + chunk]
                for k in ("top_ids", "top_logp", "log_rest", "tgt_logp", "entropy", "oov", "n_draw"):
                    a[k][g] = t[k]
                drawn.append((g, t["n_draw"].astype(np.int64), t["draw_ids"], t["draw_cnt"], t["draw_logp"]))
                excluded = max(excluded, float(t["excluded"].max(initial=0.0)))
        done_tok += sum(lengths[i] for i in b)
        if time.time() - last > 60:
            print(f"  {label}{done_tok / sum(lengths):.0%} of {sum(lengths):,} teacher tokens, "
                  f"{done_tok / (time.time() - t0):,.0f} tokens/s", flush=True)
            last = time.time()
    draw_off = np.zeros(P + 1, dtype=np.int64)
    draw_off[1:] = np.cumsum(a["n_draw"], dtype=np.int64)
    a["draw_ids"] = np.empty(int(draw_off[-1]), dtype=np.int32)
    a["draw_cnt"] = np.empty(int(draw_off[-1]), dtype=np.uint16)
    a["draw_logp"] = np.empty(int(draw_off[-1]), dtype=np.float16)
    dest = draw_off[:-1][hard]
    a["draw_ids"][dest], a["draw_cnt"][dest], a["draw_logp"][dest] = ids[hard], draws, 0.0
    for g, u, di, dc, dl in drawn:
        dest = np.repeat(draw_off[g], u) + np.arange(len(di)) - np.repeat(np.cumsum(u) - u, u)
        a["draw_ids"][dest], a["draw_cnt"][dest], a["draw_logp"][dest] = di, dc, dl
    meta = {"pos": pos_off[:-1], "draw": draw_off[pos_off[:-1]], "n_draws": draw_off[pos_off[1:]] - draw_off[pos_off[:-1]]}
    return a, meta, part_stats(a, encs, sum(lengths), time.time() - t0, excluded)


def part_stats(a: dict, encs: list[Encoded], teacher_tokens: int, seconds: float, excluded: float) -> dict:
    al = a["hard"] == 0
    out = {"rows": len(encs), "positions": int(len(al)), "aligned": int(al.sum()),
           "hard_inner": sum(e.inner for e in encs), "hard_cross": sum(e.cross for e in encs),
           "teacher_tokens": teacher_tokens, "seconds": round(seconds, 1),
           "tokens_per_s": round(teacher_tokens / max(seconds, 1e-9)), "excluded_max": excluded}
    if not al.any():
        return out
    rest = np.exp(a["log_rest"][al].astype(np.float64))
    u = a["n_draw"][al].astype(np.int64)
    oov = a["oov"][al].astype(np.float64)
    q = lambda x: {f"p{100 * v:g}": float(np.quantile(x, v)) for v in (0.5, 0.9, 0.99, 0.999)}
    return {**out, "teacher_nll": float(-a["tgt_logp"][al].astype(np.float64).mean()),
            "entropy": float(a["entropy"][al].astype(np.float64).mean()),
            "top1": float(np.exp(a["top_logp"][al, 0].astype(np.float64)).mean()),
            "rest": {"mean": float(rest.mean()), **q(rest), "max": float(rest.max()),
                     "over_1e-3": float((rest > 1e-3).mean()), "over_1e-2": float((rest > 1e-2).mean())},
            "draws_distinct": {"mean": float(u.mean()), **q(u), "max": int(u.max()), "one": float((u == 1).mean())},
            "oov": {"mean": float(oov.mean()), "max": float(oov.max()), "over_1e-3": float((oov > 1e-3).mean())}}


def write_part(out_dir: str, s: int, encs: list[Encoded], arrays: dict, meta: dict, stats: dict, sha: str) -> dict:
    """Write part s to a temporary directory, move it in place, then write its .done file. Returns the statistics."""
    final = os.path.join(out_dir, f"part_{s:05d}")
    tmp = final + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    for name in POS_ARRAYS + DRAW_ARRAYS:
        np.save(os.path.join(tmp, f"{name}.npy"), arrays[name])
    with gzip.open(os.path.join(tmp, "rows.jsonl.gz"), "wt") as f:
        for e, pos, draw, n_draws in zip(encs, meta["pos"], meta["draw"], meta["n_draws"]):
            r = {k: e.row[k] for k in ("id", "sample", "source", "problem", "solution", "answer", "correct", "finish")
                 if k in e.row}
            f.write(json.dumps({**r, "n": len(e.ids), "pos": int(pos), "draw": int(draw), "n_draws": int(n_draws)},
                               ensure_ascii=False) + "\n")
    shutil.rmtree(final, ignore_errors=True)
    os.replace(tmp, final)
    nbytes = sum(os.path.getsize(os.path.join(final, f)) for f in os.listdir(final))
    stats = {**stats, "bytes": nbytes, "bytes_per_position": round(nbytes / max(1, stats["positions"]), 1), "rows_sha": sha}
    with open(final + ".done.tmp", "w") as f:
        json.dump(stats, f, indent=1)
    os.replace(final + ".done.tmp", final + ".done")
    return stats


class TeacherTargets:
    """What score_teacher wrote to a directory: the rows of every done part and, per row, its targets (memory-mapped). A part
    copied without some of its arrays (the draws, say, for a loss that reads only the top-k) loads without them."""

    def __init__(self, out_dir: str):
        self.parts, self.rows, self.part_of = [], [], []
        for d in sorted(glob.glob(os.path.join(out_dir, "part_?????"))):
            if not os.path.exists(d + ".done"):
                continue
            self.parts.append({n: np.load(os.path.join(d, f"{n}.npy"), mmap_mode="r") for n in POS_ARRAYS + DRAW_ARRAYS
                               if os.path.exists(os.path.join(d, f"{n}.npy"))})
            for r in read_rows(os.path.join(d, "rows.jsonl.gz")):
                self.rows.append(r)
                self.part_of.append(len(self.parts) - 1)

    def __len__(self) -> int:
        return len(self.rows)

    def targets(self, i: int) -> dict[str, np.ndarray]:
        r, a = self.rows[i], self.parts[self.part_of[i]]
        out = {n: a[n][r["pos"]:r["pos"] + r["n"]] for n in POS_ARRAYS if n in a}
        out.update({n: a[n][r["draw"]:r["draw"] + r["n_draws"]] for n in DRAW_ARRAYS if n in a})
        return out


def summary(stats: list[dict]) -> str:
    """One line over parts: means weighted by aligned positions."""
    n = sum(s["aligned"] for s in stats) or 1
    w = lambda f: sum(f(s) * s["aligned"] for s in stats if "rest" in s) / n
    pos = sum(s["positions"] for s in stats)
    hard = pos - sum(s["aligned"] for s in stats)
    gb = sum(s.get("bytes", 0) for s in stats) / 1e9
    return (f"{sum(s['rows'] for s in stats):,} rows, {pos:,} positions ({hard / max(1, pos):.2%} hard labels: "
            f"{sum(s['hard_inner'] for s in stats):,} later pieces, {sum(s['hard_cross'] for s in stats)} crossing); "
            f"teacher NLL {w(lambda s: s['teacher_nll']):.3f}, top-1 {w(lambda s: s['top1']):.3f}, "
            f"mass past top-{TOP_K} {w(lambda s: s['rest']['mean']):.2e} (max {max((s['rest']['max'] for s in stats if 'rest' in s), default=0):.3f}), "
            f"{w(lambda s: s['draws_distinct']['mean']):.2f} distinct tokens per {DRAWS} draws, "
            f"folded-in mass {w(lambda s: s['oov']['mean']):.1e}, left-out mass max {max(s['excluded_max'] for s in stats):.1e}; "
            f"{gb:.2f} GB ({gb * 1e9 / max(1, pos):.0f} B/position), "
            f"{sum(s['teacher_tokens'] for s in stats) / max(1e-9, sum(s['seconds'] for s in stats)):,.0f} teacher tokens/s")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--solutions", nargs="+", required=True, help="gen_corpus shards (jsonl or jsonl.gz; globs are expanded)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--teacher", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--tokenizer", default="tokenizer/qwen38-math96k", help="the student's")
    ap.add_argument("--only-ids", default="", help="a jsonl whose ids to keep, e.g. data/pool/dev.jsonl")
    ap.add_argument("--exclude-ids", default="", help="a jsonl whose ids to leave out")
    ap.add_argument("--per-problem", type=int, default=1, help="solutions kept per problem (0: all)")
    ap.add_argument("--all-rows", action="store_true",
                    help="keep wrong and cut solutions too: a student's own samples, for on-policy distillation")
    ap.add_argument("--limit", type=int, default=0, help="only the first this many rows, for a measurement")
    ap.add_argument("--rows-per-part", type=int, default=10_000)
    ap.add_argument("--top-k", type=int, default=TOP_K)
    ap.add_argument("--draws", type=int, default=DRAWS)
    ap.add_argument("--batch-tokens", type=int, default=0, help="padded teacher tokens per forward (0: 32768 on CUDA, else 4096)")
    ap.add_argument("--chunk", type=int, default=0, help="positions per logits chunk (0: 2048 on CUDA, else 256)")
    ap.add_argument("--backend", default="auto", choices=["auto", "own", "hf"], help="auto: own (model35) on CUDA, else hf")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = pick_device(args.device)
    cuda = device.startswith("cuda")
    backend = args.backend if args.backend != "auto" else ("own" if cuda else "hf")
    if cuda:
        torch.backends.cuda.matmul.allow_tf32 = True       # exact for the logits, whose inputs are bf16 values
    paths = sorted({p for pattern in args.solutions for p in (glob.glob(pattern) or [pattern])})
    rows = select_rows(paths, read_ids(args.only_ids) if args.only_ids else None,
                       read_ids(args.exclude_ids) if args.exclude_ids else None, args.per_problem, args.limit, args.all_rows)
    R = args.rows_per_part
    n_parts = (len(rows) + R - 1) // R
    os.makedirs(args.out_dir, exist_ok=True)
    done = lambda s: os.path.join(args.out_dir, f"part_{s:05d}.done")
    for s in range(n_parts):
        if os.path.exists(done(s)):
            with open(done(s)) as f:
                if json.load(f).get("rows_sha") != rows_sha(rows[s * R:(s + 1) * R]):
                    raise SystemExit(f"{done(s)} was scored from other rows: use another --out-dir")
    mine = [s for s in range(n_parts) if s % args.num_workers == args.worker and not os.path.exists(done(s))]
    print(f"{len(rows):,} rows from {len(paths)} files in {n_parts} parts; worker {args.worker} of {args.num_workers} "
          f"has {len(mine)} to do", flush=True)
    if mine:
        from transformers import AutoTokenizer

        t = time.time()
        teacher_tok = AutoTokenizer.from_pretrained(args.teacher)
        vmap = VocabMap(args.tokenizer)
        forward, w = load_teacher(args.teacher, backend, device)
        aligner = Aligner(teacher_tok, AutoTokenizer.from_pretrained(args.tokenizer), vmap, w.shape[0])
        maps = fold_tensors(aligner.fold, vmap.new_to_old, device)
        print(f"teacher {args.teacher} ({backend} on {device}) and vocab maps ready in {time.time() - t:.0f} s; "
              f"{len(maps['trim_src']):,} teacher tokens fold into student tokens, {int(maps['left_out'].sum())} ids left out",
              flush=True)
        pad_id = teacher_tok.convert_tokens_to_ids("<|endoftext|>")
        for s in mine:
            part = rows[s * R:(s + 1) * R]
            encs, dropped = aligner.encode(part)
            gen = torch.Generator(device=device)
            gen.manual_seed(args.seed * 1_000_003 + s)
            arrays, meta, stats = score_part(encs, forward, w, maps, device, args.batch_tokens or (32_768 if cuda else 4096),
                                             args.chunk or (2048 if cuda else 256), args.top_k, args.draws, gen, pad_id,
                                             label=f"part {s}: ")
            stats = write_part(args.out_dir, s, encs, arrays, meta, {**stats, "rows_dropped": dropped}, rows_sha(part))
            print(f"part {s}: " + summary([stats]) + (f"; {dropped} rows dropped" if dropped else ""), flush=True)
    stats = []
    for p in sorted(glob.glob(os.path.join(args.out_dir, "part_*.done"))):
        with open(p) as f:
            stats.append(json.load(f))
    if stats:
        print(f"all {len(stats)} done parts of {n_parts}: " + summary(stats), flush=True)


if __name__ == "__main__":
    main()
