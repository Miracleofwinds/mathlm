"""Memory-aware losses.

With a 151,936-token vocabulary, a [B*T, V] fp32 logits tensor costs ~0.6 MB per token:
8 x 2048 tokens = 10 GB, which alone does not fit a 16 GB card. Every loss here therefore
computes logits in chunks, so the full tensor never exists. Cross entropy keeps each chunk's
log-probabilities for the backward, unless `fused` finishes the gradients in the forward or
`checkpointed` asks it to recompute them. The divergences always recompute them, under
activation checkpointing.

OPD divergences follow GKD (Agarwal et al., 2024):
    reverse_kl : KL(student || teacher)          mode-seeking, the on-policy distillation default
    forward_kl : KL(teacher || student)          mean-seeking, the classic distillation loss
    jsd        : generalised JSD_beta(teacher, student) with mixture M = beta*T + (1-beta)*S
    sampled_reverse_kl : single-sample Monte-Carlo estimator of reverse KL on the sampled token,
                         the REINFORCE-style form used by Thinking Machines' OPD write-up.

Offline distillation reads stored teacher targets instead of a live teacher (data/score_teacher.py: per position the
teacher's top-k tokens and the mass of the rest): kd_terms and chunked_kd_loss give CE, forward KL and reverse KL over those
k + 1 bins.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

DIVERGENCES = ("reverse_kl", "forward_kl", "jsd", "sampled_reverse_kl")


# --------------------------------------------------------------------------- cross entropy
def chunked_cross_entropy(hidden: torch.Tensor, lm_head_weight: torch.Tensor, targets: torch.Tensor,
                          chunk_size: int = 1024, ignore_index: int = -100, checkpointed: bool = False,
                          fused: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Sum of token cross-entropies without materialising the full logits.

    hidden:   [N, H]   final hidden states (any dtype, grad or no grad)
    targets:  [N]      token ids, `ignore_index` positions are skipped
    checkpointed:      recompute each chunk in backward. The gradients are the same. It saves the log-probabilities the
                       backward needs, vocab x 4 bytes per token, and costs one more pass over the token table.
    fused:             finish both gradients in the forward with torch's F.linear_cross_entropy. It saves the same memory at no extra pass
                       over the token table. Under bf16 the sum it returns is only as accurate as bf16: 0.12 per token too high at the start of
                       training, measured on an A100, which is enough for a log row and does not touch the gradients. Without gradients, as in
                       evaluation, it takes the loop below, whose sum is in fp32. `checkpointed` wins if both are set.
    returns:  (loss_sum fp32 scalar, n_tokens int64 scalar)
    Divide by the token count yourself so gradient accumulation stays exact.
    """
    assert hidden.dim() == 2 and targets.dim() == 1 and hidden.size(0) == targets.size(0)

    if fused and not checkpointed and torch.is_grad_enabled() and hidden.requires_grad:
        device = hidden.device.type
        dtype = torch.get_autocast_dtype(device) if torch.is_autocast_enabled(device) else hidden.dtype
        with torch.autocast(device, enabled=False):     # it picks each matmul's dtype itself, given both inputs in this one
            total = F.linear_cross_entropy(hidden.to(dtype), lm_head_weight.to(dtype), targets, reduction="sum", ignore_index=ignore_index,
                                           options=torch.nn.LinearCrossEntropyOptions(batch_chunk_size=chunk_size))
        return total.float(), (targets != ignore_index).sum()

    def _chunk(h: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        logits = F.linear(h, lm_head_weight).float()
        return F.cross_entropy(logits, t, ignore_index=ignore_index, reduction="sum")

    total = hidden.new_zeros((), dtype=torch.float32)
    for i in range(0, hidden.size(0), chunk_size):
        h, t = hidden[i:i + chunk_size], targets[i:i + chunk_size]
        if checkpointed and torch.is_grad_enabled() and hidden.requires_grad:
            total = total + checkpoint(_chunk, h, t, use_reentrant=False)
        else:
            total = total + _chunk(h, t)
    n_tokens = (targets != ignore_index).sum()
    return total, n_tokens


# --------------------------------------------------------------------------- divergences
def token_divergence(student_logits: torch.Tensor, teacher_logits: torch.Tensor, kind: str = "reverse_kl",
                     jsd_beta: float = 0.5, temperature: float = 1.0,
                     sampled_tokens: torch.Tensor | None = None) -> torch.Tensor:
    """Per-position divergence between student and teacher next-token distributions.

    student_logits, teacher_logits: [N, V]; returns [N] (fp32). Gradients flow only through
    the student side. For `sampled_reverse_kl`, pass the tokens the student actually sampled.
    """
    ls = F.log_softmax(student_logits.float() / temperature, dim=-1)
    lt = F.log_softmax(teacher_logits.float() / temperature, dim=-1)
    if kind == "reverse_kl":
        return (ls.exp() * (ls - lt)).sum(-1)
    if kind == "forward_kl":
        return (lt.exp() * (lt - ls)).sum(-1)
    if kind == "jsd":
        log_m = torch.logsumexp(torch.stack([lt + math.log(jsd_beta), ls + math.log(1.0 - jsd_beta)]), dim=0)
        return jsd_beta * (lt.exp() * (lt - log_m)).sum(-1) + (1.0 - jsd_beta) * (ls.exp() * (ls - log_m)).sum(-1)
    if kind == "sampled_reverse_kl":
        assert sampled_tokens is not None, "sampled_reverse_kl needs the sampled token ids"
        lsx = ls.gather(-1, sampled_tokens[:, None]).squeeze(-1)
        ltx = lt.gather(-1, sampled_tokens[:, None]).squeeze(-1)
        # value = log p_s(x) - log p_t(x); gradient = value.detach() * grad log p_s(x)  (score function)
        value = (lsx - ltx).detach()
        return value + (value * lsx) - (value * lsx).detach()
    raise ValueError(f"unknown divergence {kind!r}; choose from {DIVERGENCES}")


KD_LOSSES = ("ce", "fkl", "rkl")


def kd_terms(logits: torch.Tensor, tok: torch.Tensor, hard: torch.Tensor, top_ids: torch.Tensor, top_logp: torch.Tensor,
             log_rest: torch.Tensor, logp_floor: float = -30.0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per position, three losses against score_teacher's targets, from the student's fp32 logits [n, V]:
        ce   -log q(tok), the actual next token tok [n];
        fkl  KL(teacher || student) over k + 1 bins: the teacher's k listed tokens (top_ids, top_logp [n, k]) and one bin
             for the rest of the vocabulary (log_rest [n], the teacher's mass there);
        rkl  KL(student || teacher) over the same bins, the teacher's log-probabilities floored at logp_floor so that it stays
             finite where the teacher gives a bin (almost) nothing.
    The student's rest bin is a logsumexp over the unlisted tokens, exact however small it is. At a hard position (hard [n]
    bool: no teacher distribution, so score_teacher stored a one-hot target) fkl and rkl are the ce. Gradients flow only into
    the logits: fkl's is q - p on a listed token and q (1 - p_rest / q_rest) on the others; rkl's is
    q (log(Q_b / P_b) - rkl) on every token, b its bin. Returns (ce, fkl, rkl), each [n] fp32."""
    lse = torch.logsumexp(logits, -1)
    valid = top_ids >= 0                                        # a hard position lists only its token
    ids = torch.where(valid, top_ids, tok[:, None])
    log_q = logits.gather(1, ids) - lse[:, None]
    log_q_rest = torch.logsumexp(logits.scatter(1, ids, float("-inf")), -1) - lse
    ce = lse - logits.gather(1, tok[:, None]).squeeze(1)

    log_p = top_logp.float()
    log_p_rest = torch.where(hard, float("-inf"), log_rest.float())
    has_p, has_p_rest = valid & (log_p > float("-inf")), log_p_rest > float("-inf")
    fkl = (torch.where(has_p, log_p.exp() * (torch.where(has_p, log_p, 0.0) - log_q), 0.0).sum(1)
           + torch.where(has_p_rest, log_p_rest.exp() * (torch.where(has_p_rest, log_p_rest, 0.0) - log_q_rest), 0.0))
    q = torch.where(valid, log_q.exp(), 0.0)
    rkl = ((q * (log_q - torch.where(valid, log_p.clamp(min=logp_floor), 0.0))).sum(1)
           + log_q_rest.exp() * (log_q_rest - log_p_rest.clamp(min=logp_floor)))
    return ce, torch.where(hard, ce, fkl), torch.where(hard, ce, rkl)


def chunked_kd_loss(hidden: torch.Tensor, lm_head_weight: torch.Tensor, tok: torch.Tensor, hard: torch.Tensor,
                    top_ids: torch.Tensor, top_logp: torch.Tensor, log_rest: torch.Tensor, loss: str = "fkl",
                    chunk_size: int = 1024, logp_floor: float = -30.0) -> torch.Tensor:
    """Sums over positions of kd_terms, computed chunk by chunk so the full logits never exist, under activation checkpointing
    when there is a gradient (each chunk's logits are recomputed in the backward). hidden [N, H] are the final hidden states at
    the positions that predict the targets; the others are kd_terms', [N] or [N, k]. Returns a [4] fp32 tensor: the training
    loss (`loss`, one of KD_LOSSES), then ce, fkl and rkl for the log; only the first carries a gradient."""
    which = KD_LOSSES.index(loss)

    def _chunk(h, t, hd, ti, tl, lr):
        terms = kd_terms(F.linear(h, lm_head_weight).float(), t, hd, ti, tl, lr, logp_floor)
        sums = torch.stack([x.sum() for x in terms])
        return torch.cat([sums[which:which + 1], sums.detach()])

    total = hidden.new_zeros(4, dtype=torch.float32)
    for i in range(0, hidden.size(0), chunk_size):
        part = [x[i:i + chunk_size] for x in (hidden, tok, hard, top_ids, top_logp, log_rest)]
        if torch.is_grad_enabled() and hidden.requires_grad:
            total = total + checkpoint(_chunk, *part, use_reentrant=False)
        else:
            total = total + _chunk(*part)
    return total


def chunked_divergence(student_hidden: torch.Tensor, student_lm_head: torch.Tensor,
                       teacher_hidden: torch.Tensor, teacher_lm_head: torch.Tensor,
                       kind: str = "reverse_kl", chunk_size: int = 512, jsd_beta: float = 0.5,
                       temperature: float = 1.0, sampled_tokens: torch.Tensor | None = None) -> torch.Tensor:
    """Sum over positions of token_divergence, computed chunk by chunk under checkpointing.

    student_hidden: [N, Hs] (requires grad), teacher_hidden: [N, Ht] (no grad). Both already
    restricted to the positions you want to train on (e.g. completion tokens only).
    """
    assert student_hidden.size(0) == teacher_hidden.size(0)

    def _chunk(hs: torch.Tensor, ht: torch.Tensor, tok: torch.Tensor | None) -> torch.Tensor:
        s_logits = F.linear(hs, student_lm_head)
        with torch.no_grad():
            t_logits = F.linear(ht, teacher_lm_head)
        return token_divergence(s_logits, t_logits, kind, jsd_beta, temperature, tok).sum()

    total = student_hidden.new_zeros((), dtype=torch.float32)
    for i in range(0, student_hidden.size(0), chunk_size):
        hs, ht = student_hidden[i:i + chunk_size], teacher_hidden[i:i + chunk_size]
        tok = None if sampled_tokens is None else sampled_tokens[i:i + chunk_size]
        if torch.is_grad_enabled() and student_hidden.requires_grad:
            total = total + checkpoint(_chunk, hs, ht, tok, use_reentrant=False)
        else:
            total = total + _chunk(hs, ht, tok)
    return total
