"""Does step 1 move the student toward the teacher's distribution, and toward which one?

On the first N rows of the val sample kd.py used (random.Random(1234).sample of the teacher's dev rows, 1,000 rows), for
each model, per position with a teacher distribution (not hard):
  fkl, rkl, ce          as kd.py logs them (losses.kd_terms: 21 bins, top-20 + rest, teacher at T=1)
  H(Q)                  the student's entropy over its whole vocabulary
  H(P1)                 the teacher's entropy at T=1 (score_teacher's exact entropy.npy)
  H(Pg), KL(Pg || Q)    Pg: the distribution the teacher actually sampled from, emulated from its top-20:
                        temperature 0.7, then top-p 0.95 (generation: fp8_s16, T 0.7, top-p 0.95)
  q(top1), p1(top1)     student's and teacher's (T=1) probability of the teacher's most likely token
  argmax agree          student's most likely token = teacher's
Run with the repo's venv from the repo root:
  .venv/bin/python scripts/kd_fit_check.py 1000 out/midtrain2_545m/hf out/kd_fkl_545m/hf > results/kd_fkl_545m/fit_check.json
(about 11 minutes per model for 1,000 rows on an M-series Mac; scripts/plot_results.py overview --fit draws it)
--dev DIR scores another set of score_teacher rows the same way, e.g. the student's own dev samples, which kd.py's
val/student samples alike (data/stage2/midtrain2_545m/scores/dev); there the student wrote the text, at temperature 1, so
the Pg columns describe no sampling and only ce, fkl, rkl and the rest are of use.
"""
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mathlm.losses import kd_terms  # noqa: E402
from mathlm.train.kd import KDConfig, collate, collate_targets, scored_examples  # noqa: E402
from mathlm.train.sft import load_model  # noqa: E402

DEV = "data/stage1/qwen35_4b/scores/dev"
GEN_T, GEN_TOP_P = 0.7, 0.95


def gen_dist(top_logp: torch.Tensor):
    """(probs [n, k], keep [n, k]) of the sampling distribution: top-20 tempered to GEN_T, then nucleus GEN_TOP_P.
    The rest bin is left out: past the top-20 the teacher has 1.7e-4 of its mass on average, and the nucleus drops it."""
    z = top_logp / GEN_T
    p = torch.softmax(z.masked_fill(~torch.isfinite(z), float("-inf")), -1)
    ps, order = p.sort(-1, descending=True)
    before = ps.cumsum(-1) - ps                    # mass of the tokens ranked above
    keep_sorted = before < GEN_TOP_P               # the smallest set reaching GEN_TOP_P
    keep = torch.zeros_like(keep_sorted).scatter(1, order, keep_sorted)
    p = torch.where(keep, p, 0.0)
    return p / p.sum(-1, keepdim=True), keep


def run(model_path: str, examples, n_rows: int, device: str):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path)
    pad_id = tok.pad_token_id
    model = load_model(model_path, "auto", device).to(device).eval()
    W = model.lm_head.weight
    sums, n = {}, 0
    t0 = time.time()
    for i in range(0, n_rows, 4):
        batch = examples[i:min(i + 4, n_rows)]
        ids, labels, mask = collate(batch, pad_id, device)
        tg = collate_targets(batch, device)
        tt = [(ex.ref[0].targets(ex.ref[1]), ex.n_trained) for ex in batch]
        ent_p1 = torch.from_numpy(np.concatenate([np.asarray(t["entropy"][:k], dtype=np.float32) for t, k in tt])).to(device)
        with torch.no_grad():
            h = model(ids)
            targets = F.pad(labels[:, 1:], (0, 1), value=-100).reshape(-1)
            sel = targets != -100
            assert torch.equal(targets[sel], tg["tok"])
            hs = h.reshape(-1, h.size(-1))[sel]
            for c in range(0, hs.size(0), 1024):
                s = slice(c, c + 1024)
                logits = F.linear(hs[s], W).float()
                hard = tg["hard"][s]
                ce, fkl, rkl = kd_terms(logits, tg["tok"][s], hard, tg["top_ids"][s], tg["top_logp"][s], tg["log_rest"][s])
                logq = torch.log_softmax(logits, -1)
                hq = -(logq.exp() * logq).sum(-1)
                top_ids, top_logp = tg["top_ids"][s], tg["top_logp"][s]
                lq_top = logq.gather(1, top_ids.clamp(min=0))
                pg, keep = gen_dist(top_logp)
                kl_g = torch.where(keep, pg * (torch.log(pg.clamp_min(1e-30)) - lq_top), 0.0).sum(-1)
                h_g = -torch.where(keep, pg * torch.log(pg.clamp_min(1e-30)), 0.0).sum(-1)
                agree = (logits.argmax(-1) == top_ids[:, 0]).float()
                m = ~hard
                stats = {"ce": ce, "fkl": fkl, "rkl": rkl, "H(Q)": hq, "H(P1)": ent_p1[s], "H(Pg)": h_g,
                         "KL(Pg||Q)": kl_g, "q(top1)": lq_top[:, 0].exp(), "p1(top1)": top_logp[:, 0].exp(),
                         "pg(top1)": pg.gather(1, top_logp.argmax(-1, keepdim=True)).squeeze(1), "argmax agree": agree}
                for k, v in stats.items():
                    sums[k] = sums.get(k, 0.0) + float(v[m].float().sum().cpu())
                n += int(m.sum())
        print(f"  {model_path}: {min(i + 4, n_rows)}/{n_rows} rows, {time.time() - t0:.0f} s", file=sys.stderr, flush=True)
    del model
    return {k: v / n for k, v in sums.items()} | {"positions": n}


def main():
    args = sys.argv[1:]
    dev = DEV
    if args[:1] == ["--dev"]:
        dev, args = args[1], args[2:]
    n_rows, paths = int(args[0]), args[1:]
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(paths[0])
    examples, _ = scored_examples(dev, tok, KDConfig().instruction, 4096)
    if len(examples) > 1000:
        examples = random.Random(1234).sample(examples, 1000)      # kd.py's val sample (eval_rows 1000)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    out = {p: run(p, examples, n_rows, device) | {"dev": dev} for p in paths}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
