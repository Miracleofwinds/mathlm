"""On-policy distillation (OPD), GKD-style, written from scratch on top of transformers.

Each step:
  1. sample prompts; the *student* generates completions (that is what makes it on-policy)
  2. run teacher and student forward over prompt+completion
  3. per completion token, minimise a divergence between the two next-token distributions
     (reverse KL by default; forward KL / JSD / sampled-token estimator for ablations)
  4. with probability 1 - on_policy_fraction, use a teacher-written solution instead of a
     student sample (GKD's lambda; lambda=0 is plain sequence-level KD, lambda=1 is pure OPD)

Logged per step: divergence per token, completion length, how many samples ended cleanly,
and, if the prompt rows carry an "answer", the accuracy of the student's own samples, which
is a free on-policy accuracy curve.

    python -m mathlm.train.opd configs/opd_100m.yaml
    python -m mathlm.train.opd configs/opd_100m.yaml --set teacher=Qwen/Qwen3.5-2B --set divergence=jsd

Teachers must share the student's vocab: Qwen3.5 / 3.6 / 3.8 all use one tokenizer, Qwen3 does not.
"""
from __future__ import annotations

import argparse
import os
import random
import time
from dataclasses import dataclass

import torch

from ..chat import MATH_INSTRUCTION, end_token_ids, format_example, format_prompt
from ..data.problem_sets import extract_prediction, is_correct, read_jsonl
from ..losses import DIVERGENCES, chunked_divergence
from .common import RunLogger, autocast_ctx, configure_optimizer, load_config, lr_at, pick_device, pick_dtype, set_seed


@dataclass
class OPDConfig:
    out_dir: str = "out/opd_100m"
    run_name: str = ""
    student: str = "out/sft_100m/hf"
    teacher: str = "Qwen/Qwen3.5-4B"
    prompts_jsonl: str = "data/sft/prompts_train.jsonl"   # {"problem", "answer"?}
    offpolicy_jsonl: str = ""                              # {"problem", "solution"} written by the teacher
    on_policy_fraction: float = 1.0
    instruction: str = MATH_INSTRUCTION
    steps: int = 1000
    prompts_per_step: int = 8
    samples_per_prompt: int = 2
    max_prompt_len: int = 512
    max_new_tokens: int = 512
    temperature: float = 1.0
    top_p: float = 1.0
    divergence: str = "reverse_kl"      # reverse_kl | forward_kl | jsd | sampled_reverse_kl
    jsd_beta: float = 0.5
    kd_temperature: float = 1.0
    lr: float = 2e-5
    min_lr_ratio: float = 0.1
    warmup_steps: int = 20
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    micro_batch_size: int = 8           # sequences per divergence forward
    loss_chunk: int = 512
    teacher_dtype: str = "bf16"
    log_interval: int = 1
    save_interval: int = 200
    device: str = "auto"
    dtype: str = "auto"
    seed: int = 0
    wandb: bool = False
    wandb_project: str = "mathlm"


def completion_mask(comp: torch.Tensor, end_ids: list[int]) -> torch.Tensor:
    """1 for completion tokens up to and including the first end token, 0 afterwards."""
    is_end = torch.isin(comp, torch.tensor(end_ids, device=comp.device))
    ended_before = is_end.cumsum(1) - is_end.long()
    return (ended_before == 0).long()


def divergence_pass(student, teacher, seqs, attn, train_mask, cfg: OPDConfig, device, dtype, n_norm: int) -> float:
    """Backward of (sum of per-token divergence over train_mask) / n_norm, in micro-batches."""
    pos = (attn.cumsum(1) - 1).clamp(min=0)
    total = 0.0
    for i in range(0, seqs.size(0), cfg.micro_batch_size):
        s, a, p, m = (t[i:i + cfg.micro_batch_size] for t in (seqs, attn, pos, train_mask))
        sel = m[:, 1:].bool()                      # hidden at t predicts token t+1
        if not bool(sel.any()):
            continue
        with autocast_ctx(device, dtype):
            with torch.no_grad():
                ht = teacher.model(input_ids=s, attention_mask=a, position_ids=p).last_hidden_state
            hs = student.model(input_ids=s, attention_mask=a, position_ids=p).last_hidden_state
            hs_sel, ht_sel = hs[:, :-1][sel], ht[:, :-1][sel]
            tok_sel = s[:, 1:][sel]
            div_sum = chunked_divergence(hs_sel, student.lm_head.weight, ht_sel, teacher.lm_head.weight,
                                         cfg.divergence, cfg.loss_chunk, cfg.jsd_beta, cfg.kd_temperature, tok_sel)
        loss = div_sum / max(1, n_norm)
        loss.backward()
        total += div_sum.item()
    return total


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", nargs="?", default=None)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()
    cfg = load_config(OPDConfig, args.config, args.set)
    assert cfg.divergence in DIVERGENCES, f"divergence must be one of {DIVERGENCES}"
    device = pick_device(cfg.device)
    dtype = pick_dtype(cfg.dtype, device)
    set_seed(cfg.seed)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(cfg.student)
    tok.padding_side = "left"
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    end_ids = end_token_ids(tok)
    t_tok = AutoTokenizer.from_pretrained(cfg.teacher)
    assert t_tok.get_vocab() == tok.get_vocab(), "student and teacher must share a tokenizer for token-level OPD"

    student = AutoModelForCausalLM.from_pretrained(cfg.student, dtype=torch.float32).to(device)
    student.train()
    teacher = AutoModelForCausalLM.from_pretrained(cfg.teacher, dtype=pick_dtype(cfg.teacher_dtype, device)).to(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    print(f"student {sum(p.numel() for p in student.parameters())/1e6:.0f}M, "
          f"teacher {sum(p.numel() for p in teacher.parameters())/1e9:.2f}B, device={device}")

    prompts = read_jsonl(cfg.prompts_jsonl)
    offpolicy = read_jsonl(cfg.offpolicy_jsonl) if cfg.offpolicy_jsonl and cfg.on_policy_fraction < 1 else []
    rng = random.Random(cfg.seed)
    optimizer = configure_optimizer(student, cfg.lr, cfg.weight_decay, (0.9, 0.95), device)
    logger = RunLogger(cfg.out_dir, cfg, cfg.wandb, cfg.wandb_project, cfg.run_name)
    t0 = time.time()
    n_seq = cfg.prompts_per_step * cfg.samples_per_prompt

    for step in range(cfg.steps):
        lr = lr_at(step, cfg.steps, cfg.lr, cfg.warmup_steps, 0.0, cfg.min_lr_ratio, "cosine")
        for g in optimizer.param_groups:
            g["lr"] = lr
        on_policy = not offpolicy or rng.random() < cfg.on_policy_fraction
        rec: dict = {"lr": lr, "on_policy": int(on_policy)}

        if on_policy:
            rows = [r for r in rng.choices(prompts, k=cfg.prompts_per_step) for _ in range(cfg.samples_per_prompt)]
            texts = [format_prompt(r["problem"], cfg.instruction or None) for r in rows]
            enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=cfg.max_prompt_len).to(device)
            student.eval()
            with torch.no_grad(), autocast_ctx(device, dtype):
                gen = student.generate(**enc, do_sample=True, temperature=cfg.temperature, top_p=cfg.top_p,
                                       max_new_tokens=cfg.max_new_tokens, eos_token_id=end_ids, pad_token_id=pad_id)
            student.train()
            P = enc["input_ids"].size(1)
            comp = gen[:, P:]
            cmask = completion_mask(comp, end_ids)
            seqs = gen
            attn = torch.cat([enc["attention_mask"], cmask], dim=1)
            train_mask = torch.cat([torch.zeros_like(enc["attention_mask"]), cmask], dim=1)
            lengths = cmask.sum(1)
            rec["comp_len"] = float(lengths.float().mean())
            rec["ended"] = float(torch.isin(comp, torch.tensor(end_ids, device=device)).any(1).float().mean())
            if all("answer" in r for r in rows):
                dec = tok.batch_decode([c[:int(n)] for c, n in zip(comp, lengths)], skip_special_tokens=True)
                rec["sample_acc"] = sum(is_correct(extract_prediction(d), r["answer"]) for d, r in zip(dec, rows)) / len(rows)
        else:
            rows = rng.sample(offpolicy, min(n_seq, len(offpolicy)))
            pairs = [format_example(r["problem"], r["solution"], cfg.instruction or None) for r in rows]
            p_ids = [tok.encode(p, add_special_tokens=False)[-cfg.max_prompt_len:] for p, _ in pairs]
            c_ids = [tok.encode(c, add_special_tokens=False)[:cfg.max_new_tokens] for _, c in pairs]
            L = max(len(p) + len(c) for p, c in zip(p_ids, c_ids))
            seqs = torch.full((len(rows), L), pad_id, dtype=torch.long)
            attn = torch.zeros((len(rows), L), dtype=torch.long)
            train_mask = torch.zeros((len(rows), L), dtype=torch.long)
            for i, (p, c) in enumerate(zip(p_ids, c_ids)):      # right padding is fine here (no generation)
                seqs[i, :len(p) + len(c)] = torch.tensor(p + c)
                attn[i, :len(p) + len(c)] = 1
                train_mask[i, len(p):len(p) + len(c)] = 1
            seqs, attn, train_mask = seqs.to(device), attn.to(device), train_mask.to(device)
            rec["comp_len"] = float(train_mask.sum(1).float().mean())

        n_tokens = int(train_mask[:, 1:].sum())
        div_total = divergence_pass(student, teacher, seqs, attn, train_mask, cfg, device, dtype, n_tokens)
        gn = torch.nn.utils.clip_grad_norm_(student.parameters(), cfg.grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        rec.update({f"{cfg.divergence}/token": div_total / max(1, n_tokens), "tokens": n_tokens,
                    "grad_norm": float(gn), "elapsed": time.time() - t0})
        if step % cfg.log_interval == 0:
            logger.log(rec, step=step)
        if cfg.save_interval > 0 and (step + 1) % cfg.save_interval == 0:
            _save(student, tok, cfg.out_dir, end_ids, pad_id)

    _save(student, tok, cfg.out_dir, end_ids, pad_id)
    print(f"saved OPD student to {cfg.out_dir}")


def _save(student, tok, out_dir, end_ids, pad_id):
    student.generation_config.eos_token_id = end_ids
    student.generation_config.pad_token_id = pad_id
    student.save_pretrained(out_dir, state_dict={k: v.to(torch.bfloat16) for k, v in student.state_dict().items()})
    tok.save_pretrained(out_dir)


if __name__ == "__main__":
    main()
