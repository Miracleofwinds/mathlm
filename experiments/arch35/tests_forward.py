# Forward-only structure tests on Qwen3.5-0.8B: check, memory, probe, carry, price.
# Output is plain ASCII and every line is flushed, so a crash loses nothing.
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from q35 import AB, COL, DEV, collect, eig, float_dev, hidden, load, load_testdata, mq, stop

LN2 = math.log(2)


def layer_lists(m):
    full = [i for i, l in enumerate(m.model.layers) if l.block_type == "full_attention"]
    lin = [i for i, l in enumerate(m.model.layers) if l.block_type != "full_attention"]
    return full, lin


def fit(m, rows):
    """Everything the cuts need, measured on rows the test does not use."""
    cfg = m.config
    Hl, Dk, Dv = cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim
    Df, Kv, h = cfg.head_dim, cfg.num_key_value_heads, cfg.hidden_size
    dt, dev = float_dev(), DEV["d"]
    c = dict(k={}, v={}, kf={}, vf={}, xn={}, xm={}, rule={}, zg={}, zn={}, gg={}, gn={}, g={}, b={}, n={}, mq={}, mk={})

    def fn_kernel(li, q, k, v, g, b):
        if li not in c["k"]:
            c["k"][li] = torch.zeros(Hl, Dk, Dk, dtype=dt, device=dev)
            c["v"][li] = torch.zeros(Hl, Dv, Dv, dtype=dt, device=dev)
        for x in (mq.l2norm(q[0]), mq.l2norm(k[0])):
            f = x.to(dt)
            c["k"][li] += torch.einsum("thi,thj->hij", f, f)
        c["mq"][li] = c["mq"].get(li, 0) + mq.l2norm(q[0]).sum(0).detach()
        c["mk"][li] = c["mk"].get(li, 0) + mq.l2norm(k[0]).sum(0).detach()
        f = v[0].to(dt)
        c["v"][li] += torch.einsum("thi,thj->hij", f, f)
        c["g"][li] = c["g"].get(li, 0) + g[0].sum(0).detach()
        c["b"][li] = c["b"].get(li, 0) + b[0].sum(0).detach()
        c["n"][li] = c["n"].get(li, 0) + g.shape[1]

    def fn_z(li, gate):
        c["zg"][li] = c["zg"].get(li, 0.0) + float(gate.mean())
        c["zn"][li] = c["zn"].get(li, 0) + 1

    def fn_read(li, which, x, out):
        nm = "xn" if which == 0 else "xm"
        f = out[0].to(dt)
        if li not in c[nm]:
            c[nm][li] = torch.zeros(h, h, dtype=dt, device=dev)
        c[nm][li] += f.T @ f

    def fn_mlp(li, g, u):
        c["rule"][li] = c["rule"].get(li, 0) + ((g * u)[0] ** 2).sum(0).to(dt)

    def fn_qfull(li, q, g):
        c["gg"][li] = c["gg"].get(li, 0.0) + float(g.mean())
        c["gn"][li] = c["gn"].get(li, 0) + 1

    def fn_kfull(li, x, is_query):
        if li not in c["kf"]:
            c["kf"][li] = torch.zeros(Kv, Df, Df, dtype=dt, device=dev)
        f = x[0].to(dt)
        if is_query:                 # each key group serves several query heads
            group = f.shape[1] // Kv
            for g_ in range(Kv):
                ff = f[:, g_ * group:(g_ + 1) * group].reshape(-1, Df)
                c["kf"][li][g_] += (ff.T @ ff) / group
        else:
            c["kf"][li] += torch.einsum("tgi,tgj->gij", f, f)

    def fn_vfull(li, out):
        f = out[0].to(dt)
        if li not in c["vf"]:
            c["vf"][li] = torch.zeros(Kv * Df, Kv * Df, dtype=dt, device=dev)
        c["vf"][li] += f.T @ f

    collect(fn_kernel=fn_kernel, fn_z=fn_z, fn_read=fn_read, fn_mlp=fn_mlp, fn_qfull=fn_qfull, fn_kfull=fn_kfull, fn_vfull=fn_vfull)
    for x, _ in rows:
        hidden(m, x)
    stop()
    # half-life per head in tokens, and how many writes the head still holds (beta / (1 - decay per token))
    c["hl"], c["items"], c["beta"] = {}, {}, {}
    for li in c["g"]:
        g = (c["g"][li] / c["n"][li]).float()
        b = (c["b"][li] / c["n"][li]).float()
        c["hl"][li] = LN2 / (-g).clamp(min=1e-9)
        c["items"][li] = b / (1 - g.exp()).clamp(min=1e-9)
        c["beta"][li] = b
    return c


def bucket(hl):
    return {"fast": hl < 2, "mid": (hl >= 2) & (hl < 32), "slow": hl >= 32}


def blind(c, lin, which="all"):
    """Constant key per head (its mean direction) and a query that reads at the usual size, for the heads chosen."""
    out = {}
    for li in lin:
        mk_ = c["mk"][li] / c["n"][li]
        mq_ = c["mq"][li] / c["n"][li]
        e = mk_ / mk_.norm(dim=-1, keepdim=True).clamp(min=1e-9)
        cc = (mq_ * mk_).sum(-1).abs().clamp(min=1e-3)
        mask = torch.ones(len(cc), dtype=torch.bool, device=e.device) if which == "all" else bucket(c["hl"][li])[which]
        out[li] = dict(e=e, c=cc, mask=mask)
    return out


EIG = {}


def top(key, cov, r):
    if key not in EIG:
        EIG[key] = eig(cov)
    return EIG[key][1][:, -r:]


def topg(key, cov, r):
    if key not in EIG:
        EIG[key] = eig(cov)
    vals, vecs = EIG[key]
    g = math.sqrt(float(vals.clamp(min=0).sum() / vals[-r:].clamp(min=0).sum()))
    return vecs[:, -r:], g


def rule_mask(m, c, fr, layers=None):
    out = {}
    for i, layer in enumerate(m.model.layers):
        if layers is not None and i not in layers:
            continue
        e = c["rule"][i] * layer.mlp.down_proj.weight.detach().pow(2).sum(0).to(c["rule"][i].dtype)
        idx = torch.argsort(e, descending=True)[: int(len(e) * fr)]
        mk = torch.zeros(len(e), device=DEV["d"])
        mk[idx] = 1
        out[i] = mk
    return out


def key_cut(c, lin, r):
    return {li: [top(("k", li, h), c["k"][li][h], r) for h in range(c["k"][li].shape[0])] for li in lin}


def val_cut(c, lin, r):
    return {li: [top(("v", li, h), c["v"][li][h], r) for h in range(c["v"][li].shape[0])] for li in lin}


def life_keys(c, lin):
    """Key dims matched to how many writes each head holds: r = 2 x items, as a power of two, clamped to [16, 128]."""
    out, saved, Dk, hs = {}, 0, c["k"][lin[0]].shape[-1], DEV["hidden"]
    rs = []
    for li in lin:
        out[li] = []
        for h in range(c["k"][li].shape[0]):
            r = int(max(16, min(Dk, 2 ** math.ceil(math.log2(max(2 * float(c["items"][li][h]), 1))))))
            rs.append(r)
            out[li].append(None if r == Dk else top(("k", li, h), c["k"][li][h], r))
            saved += 2 * hs * (Dk - r)
    return out, saved, rs


class RankCut:
    """Replace weight rows by their best rank-r approximation for the length of a with-block."""
    cache = {}

    def __init__(self, items, r):
        self.items, self.r = items, r

    def __enter__(self):
        self.saved = []
        for key, mod, rows in self.items:
            w = mod.weight.data
            self.saved.append((mod, w.clone()))
            sub = w if rows is None else w[rows]
            if key not in RankCut.cache:
                d = "cpu" if DEV["d"].type == "mps" else DEV["d"]
                U, S, Vh = torch.linalg.svd(sub.to(d), full_matrices=False)
                RankCut.cache[key] = (U.cpu(), S.cpu(), Vh.cpu())
            U, S, Vh = RankCut.cache[key]
            approx = ((U[:, : self.r] * S[: self.r]) @ Vh[: self.r]).to(w.device, w.dtype)
            if rows is None:
                mod.weight.data.copy_(approx)
            else:
                mod.weight.data[rows] = approx

    def __exit__(self, *a):
        for mod, w in self.saved:
            mod.weight.data.copy_(w)


def rank_saved(mn, r):
    m_, n_ = mn
    return (m_ * n_ - r * (m_ + n_)) / 1e6


def rank_groups(m):
    """Which rows of which matrices each named projection owns, plus its shape (rows, columns)."""
    cfg = m.config
    full, lin = layer_lists(m)
    h, Hl, Dk, Dv, H, Df, ffn = cfg.hidden_size, cfg.linear_num_key_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim, cfg.num_attention_heads, cfg.head_dim, cfg.intermediate_size
    Kd, Vd = Hl * Dk, cfg.linear_num_value_heads * Dv
    L = m.model.layers
    q_rows = torch.arange(0, Kd)
    k_rows = torch.arange(Kd, 2 * Kd)
    v_rows = torch.arange(2 * Kd, 2 * Kd + Vd)
    gate_rows = torch.cat([torch.arange(i * 2 * Df + Df, (i + 1) * 2 * Df) for i in range(H)])
    query_rows = torch.cat([torch.arange(i * 2 * Df, i * 2 * Df + Df) for i in range(H)])
    return {
        "linear Q": ([(("Q", i), L[i].linear_attn.in_proj_qkv, q_rows) for i in lin], (Kd, h)),
        "linear K": ([(("K", i), L[i].linear_attn.in_proj_qkv, k_rows) for i in lin], (Kd, h)),
        "linear V": ([(("V", i), L[i].linear_attn.in_proj_qkv, v_rows) for i in lin], (Vd, h)),
        "linear z": ([(("z", i), L[i].linear_attn.in_proj_z, None) for i in lin], (Vd, h)),
        "linear out": ([(("o", i), L[i].linear_attn.out_proj, None) for i in lin], (h, Vd)),
        "full query": ([(("fq", i), L[i].self_attn.q_proj, query_rows) for i in full], (H * Df, h)),
        "full gate": ([(("fg", i), L[i].self_attn.q_proj, gate_rows) for i in full], (H * Df, h)),
        "full out": ([(("fo", i), L[i].self_attn.o_proj, None) for i in full], (h, H * Df)),
        "mlp gate": ([(("mg", i), L[i].mlp.gate_proj, None) for i in range(len(L))], (ffn, h)),
        "mlp up": ([(("mu", i), L[i].mlp.up_proj, None) for i in range(len(L))], (ffn, h)),
        "mlp down": ([(("md", i), L[i].mlp.down_proj, None) for i in range(len(L))], (h, ffn)),
    }


def settings(m, c):
    """Yields (label, intervention, parameters saved in M if built in, rank cut or None). Lazy, so a crash in one does not lose the rest."""
    cfg = m.config
    full, lin = layer_lists(m)
    h, Hl, Dk, Dv, H, Df, ffn, L = cfg.hidden_size, cfg.linear_num_key_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim, cfg.num_attention_heads, cfg.head_dim, cfg.intermediate_size, len(m.model.layers)
    E, M, Z = set(range(0, L // 3)), set(range(L // 3, 2 * L // 3)), set(range(2 * L // 3, L))
    head_params = h * Dk * 5           # Q, K, V, z and out for one head
    for r in (64, 32):
        yield f"linear: key dims {r}/{Dk}", {"gdn_key": key_cut(c, lin, r)}, len(lin) * 2 * h * Hl * (Dk - r) / 1e6, None
    ab, saved, rs = life_keys(c, lin)
    yield f"linear: key dims matched to retention (mean r={np.mean(rs):.0f})", {"gdn_key": ab}, saved / 1e6, None
    for nm, grp in (("early", E), ("mid", M), ("late", Z)):
        ls = [i for i in lin if i in grp]
        yield f"linear: key dims 64/{Dk}, {nm} layers", {"gdn_key": key_cut(c, ls, 64)}, len(ls) * 2 * h * Hl * (Dk - 64) / 1e6, None
    for r in (64, 32):
        yield f"linear: value dims {r}/{Dv}", {"gdn_val": val_cut(c, lin, r)}, len(lin) * 3 * h * Hl * (Dv - r) / 1e6, None
    for nm, grp in (("early", E), ("mid", M), ("late", Z)):
        ls = [i for i in lin if i in grp]
        yield f"linear: value dims 64/{Dv}, {nm} layers", {"gdn_val": val_cut(c, ls, 64)}, len(ls) * 3 * h * Hl * (Dv - 64) / 1e6, None
    yield "linear: read with write key (tie Q=K)", {"gdn_tie_qk": 1}, len(lin) * h * Hl * Dk / 1e6, None
    yield "linear: one gate per head (z)", {"z_head": 1}, len(lin) * h * (Hl * Dv - Hl) / 1e6, None
    yield "linear: no gate z", {"z_off": {li: c["zg"][li] / c["zn"][li] for li in lin}}, len(lin) * h * Hl * Dv / 1e6, None
    for f_ in (10.0, 100.0):
        yield f"linear: forget {int(f_)}x faster", {"gdn_decay": f_}, 0, None
    yield "linear: conv without delay", {"conv_now": 1}, 0, None
    masks = {li: bucket(c["hl"][li]) for li in lin}
    n = {k: sum(int(masks[li][k].sum()) for li in lin) for k in ("fast", "mid", "slow")}
    for k in ("fast", "mid", "slow"):
        yield f"linear: {k} heads off ({n[k]} of {sum(n.values())})", {"head_off": {li: masks[li][k] for li in lin}}, n[k] * head_params / 1e6, None
    yield "linear: content-blind reads, all heads", {"gdn_blind": blind(c, lin)}, len(lin) * 2 * h * Hl * Dk / 1e6, None
    for k in ("fast", "mid", "slow"):
        yield f"linear: content-blind reads, {k} heads", {"gdn_blind": blind(c, lin, k)}, n[k] * 2 * h * Dk / 1e6, None
    for nm, grp in (("early", E), ("mid", M), ("late", Z)):
        ls = [i for i in lin if i in grp]
        yield f"linear: content-blind reads, {nm} layers", {"gdn_blind": blind(c, ls)}, len(ls) * 2 * h * Hl * Dk / 1e6, None
    yield "linear: fast heads made memoryless", {"head_decay": {li: torch.where(masks[li]["fast"], torch.tensor(100.0, device=DEV["d"]), torch.tensor(1.0, device=DEV["d"])) for li in lin}}, 0, None
    groups = rank_groups(m)
    for nm, rs_ in (("linear Q", (256, 128)), ("linear K", (256, 128)), ("linear V", (256, 128)), ("linear z", (256, 128)), ("linear out", (512, 256))):
        items, mn = groups[nm]
        for r in rs_:
            yield f"rank: {nm} {r}", {}, len(items) * rank_saved(mn, r), RankCut(items, r)
    yield "full: K,Q dims 128/256 per group", {"full_key": {li: [top(("kf", li, g_), c["kf"][li][g_], 128) for g_ in range(c["kf"][li].shape[0])] for li in full}}, len(full) * h * (H + cfg.num_key_value_heads) * 128 / 1e6, None
    yield "full: V rank 256/512", {"full_val": {li: top(("vf", li), c["vf"][li], 256) for li in full}}, len(full) * h * 256 / 1e6, None
    yield "full: one gate per head", {"gate_head": 1}, len(full) * h * (H * Df - H) / 1e6, None
    yield "full: no gate", {"gate_off": {li: c["gg"][li] / c["gn"][li] for li in full}}, len(full) * h * H * Df / 1e6, None
    yield "full: RoPE off", {"rope_off": 1}, 0, None
    for w in (512, 128, 64):
        yield f"full: reach {w}", {"reach": w}, 0, None
    for nm, rs_ in (("full query", (512, 256)), ("full gate", (256, 128)), ("full out", (512, 256))):
        items, mn = groups[nm]
        for r in rs_:
            yield f"rank: {nm} {r}", {}, len(items) * rank_saved(mn, r), RankCut(items, r)
    for fr in (0.75, 0.5, 0.25):
        yield f"MLP: top {int(fr * 100)}% units", {"rules": rule_mask(m, c, fr)}, L * 3 * h * ffn * (1 - fr) / 1e6, None
    for nm, grp in (("early", E), ("mid", M), ("late", Z)):
        yield f"MLP: top 50% units, {nm} layers", {"rules": rule_mask(m, c, 0.5, grp)}, len(grp) * 3 * h * ffn * 0.5 / 1e6, None
    for nm in ("mlp gate", "mlp up", "mlp down"):
        items, mn = groups[nm]
        for r in (512, 256):
            yield f"rank: {nm} {r}", {}, len(items) * rank_saved(mn, r), RankCut(items, r)
    body = sum(p.numel() for n_, p in m.model.named_parameters() if "embed_tokens" not in n_) / 1e6
    for r in (768, 512):
        yield f"bus: read top {r}/{h} dims", {"bus": {i: (topg(("xn", i), c["xn"][i], r), topg(("xm", i), c["xm"][i], r)) for i in range(L)}}, body * (1 - r / h), None
    fsz, lsz, msz = (H * Df * 2 + cfg.num_key_value_heads * Df * 2 + H * Df) * h / 1e6, (2 * Hl * Dk + 3 * cfg.linear_num_value_heads * Dv) * h / 1e6, 3 * ffn * h / 1e6
    yield "remove every full-attention write", {"skip_full": full}, len(full) * fsz, None
    yield "remove every 2nd full-attention write", {"skip_full": full[::2]}, len(full[::2]) * fsz, None
    yield "remove every linear-attention write", {"skip_linear": lin}, len(lin) * lsz, None
    yield "remove every 2nd linear-attention write", {"skip_linear": lin[::2]}, len(lin[::2]) * lsz, None
    for nm, grp in (("early", E), ("mid", M), ("late", Z)):
        ls = [i for i in lin if i in grp]
        yield f"remove linear-attention writes, {nm} layers", {"skip_linear": ls}, len(ls) * lsz, None
        fs = [i for i in full if i in grp]
        yield f"remove full-attention writes, {nm} layers", {"skip_full": fs}, len(fs) * fsz, None
    for li in full:
        yield f"remove full-attn write, layer {li + 1}", {"skip_full": [li]}, fsz, None
    for li in (0, 5, 12, 18, 21, 22):
        yield f"remove linear-attn write, layer {li + 1}", {"skip_linear": [li]}, lsz, None
    for li in (0, 5, 12, 18, 21, 23):
        yield f"remove MLP write, layer {li + 1}", {"skip_mlp": [li]}, msz, None


def evaluate_base(m, W, rows, cls):
    base, n, nll = [], 0, 0.0
    for x, s in rows:
        hh = hidden(m, x)
        pos = torch.arange(max(s - 1, 0), len(x) - 1, device=hh.device)
        hs = hh[pos]
        y = torch.as_tensor(x[pos.cpu().numpy() + 1], device=hh.device)
        lp = torch.log_softmax(hs @ W.T, -1)
        nll += float(-lp.gather(1, y[:, None]).sum())
        n += len(pos)
        base.append((hs, y))       # keep the hidden states: 1024 per token, not 248K log-probs per token
    return base, n, nll / n


@torch.inference_mode()
def evaluate(m, W, rows, base, n, cls):
    kl = dn = ag = 0.0
    kc, nc = np.zeros(4), np.zeros(4)
    for (x, s), (hs, y) in zip(rows, base):
        hh = hidden(m, x)
        pos = torch.arange(max(s - 1, 0), len(x) - 1, device=hh.device)
        lp = torch.log_softmax(hh[pos] @ W.T, -1)
        b = torch.log_softmax(hs @ W.T, -1)
        per = (b.exp() * (b - lp)).sum(-1)
        kl += float(per.sum())
        dn += float((b.gather(1, y[:, None]) - lp.gather(1, y[:, None])).sum())
        ag += float((lp.argmax(1) == b.argmax(1)).sum())
        cl = torch.as_tensor(cls[y.cpu().numpy()], device=hh.device)
        for j in range(4):
            mk = cl == j
            kc[j] += float(per[mk].sum())
            nc[j] += int(mk.sum())
    return kl / n, dn / n, ag / n, kc / np.maximum(nc, 1)


def price(m, td, a):
    W = m.lm_head.weight.detach()
    cut_n = None if not a.quick else 26
    result = {}
    sets = [
        ("math solutions", td["math"][:30], td["math"][30:90]),
        ("finemath", td["finemath"][:20], td["finemath"][20:60]),
        ("fineweb-edu", td["fineweb"][:20], td["fineweb"][20:60]),
    ]
    if a.quick:
        sets = [(n_, r[:4], r[4:8]) for n_, r, _ in [(s[0], s[1], None) for s in sets]][:1]
    want = [s for s in sets if s[0].split()[0].split("-")[0] in a.price_sets]
    for name, fit_rows, test_rows in want:
        t0 = time.time()
        EIG.clear()
        c = fit(m, fit_rows)
        AB.clear()
        base, n, nll = evaluate_base(m, W, test_rows, td["cls"])
        print(f"\n===== {name}: {n} test tokens, baseline NLL {nll:.3f}, fit+base {time.time() - t0:.0f}s =====", flush=True)
        print(f"{'cut':52s} {'saved(M)':>8s} {'KL':>7s} {'KL/10M':>7s} {'dNLL':>7s} {'agree':>5s} | KL by next-token class: space digit word symbol | seconds")
        rows_out = []
        for i, (label, ab, saved, cut) in enumerate(settings(m, c)):
            if cut_n and i >= cut_n:
                break
            t1 = time.time()
            AB.clear()
            AB.update(ab)
            if cut is None:
                k, dn, ag, kc = evaluate(m, W, test_rows, base, n, td["cls"])
            else:
                with cut:
                    k, dn, ag, kc = evaluate(m, W, test_rows, base, n, td["cls"])
            AB.clear()
            per = k / (saved / 10) if saved > 0 else float("nan")
            print(f"{label:52s} {saved:8.1f} {k:7.3f} {per:7.3f} {dn:7.3f} {ag:5.2f} | " + " ".join(f"{v:5.2f}" for v in kc) + f" | {time.time() - t1:.0f}", flush=True)
            rows_out.append(dict(label=label, saved=saved, kl=k, dnll=dn, agree=ag, kl_class=kc.tolist()))
        result[name] = dict(n=n, nll=nll, cuts=rows_out)
        (Path(a.out) / "price.json").write_text(json.dumps(result, indent=0), encoding="utf-8")
    print("done", flush=True)


def probe(m, td, a):
    W = m.lm_head.weight.detach()
    full, lin = layer_lists(m)
    c = fit(m, td["math"][:15] if not a.quick else td["math"][:3])
    masks = {li: bucket(c["hl"][li]) for li in lin}
    L = len(m.model.layers)
    SET = [
        ("baseline", {}),
        ("full-attention writes off", {"skip_full": full}),
        ("linear-attention writes off", {"skip_linear": lin}),
        ("linear: fast heads off", {"head_off": {li: masks[li]["fast"] for li in lin}}),
        ("linear: mid heads off", {"head_off": {li: masks[li]["mid"] for li in lin}}),
        ("linear: slow heads off", {"head_off": {li: masks[li]["slow"] for li in lin}}),
        ("linear: forget 100x faster", {"gdn_decay": 100.0}),
        ("linear: content-blind, all heads", {"gdn_blind": blind(c, lin)}),
        ("linear: content-blind, fast heads", {"gdn_blind": blind(c, lin, "fast")}),
        ("linear: content-blind, mid heads", {"gdn_blind": blind(c, lin, "mid")}),
        ("linear: content-blind, slow heads", {"gdn_blind": blind(c, lin, "slow")}),
        ("linear: no conv delay", {"conv_now": 1}),
        ("linear: read with write key", {"gdn_tie_qk": 1}),
        ("linear: key dims 32", {"gdn_key": key_cut(c, lin, 32)}),
        ("linear: value dims 32", {"gdn_val": val_cut(c, lin, 32)}),
        ("linear: no gate z", {"z_off": {li: c["zg"][li] / c["zn"][li] for li in lin}}),
        ("full: no gate", {"gate_off": {li: c["gg"][li] / c["gn"][li] for li in full}}),
        ("full: RoPE off", {"rope_off": 1}),
        ("full: reach 64", {"reach": 64}),
        ("MLP top 50%", {"rules": rule_mask(m, c, 0.5)}),
        ("MLP top 25%", {"rules": rule_mask(m, c, 0.25)}),
        ("MLP top 25%, first 8 layers", {"rules": rule_mask(m, c, 0.25, set(range(0, 8)))}),
        ("MLP top 25%, last 8 layers", {"rules": rule_mask(m, c, 0.25, set(range(L - 8, L)))}),
    ]
    names = list(td["tasks"])
    print({k: sum(len(t[1]) for t in v) for k, v in td["tasks"].items()}, flush=True)
    res = {}
    for label, ab in SET:
        t0 = time.time()
        AB.clear()
        AB.update(ab)
        row = {}
        for tn in names:
            hit, lp = [], []
            for toks, tg in td["tasks"][tn]:
                h = hidden(m, toks)
                pos = torch.tensor([p - 1 for p, _ in tg], device=h.device)
                y = torch.tensor([t for _, t in tg], device=h.device)
                lp_ = torch.log_softmax(h[pos] @ W.T, -1)
                hit.append((lp_.argmax(1) == y).float().cpu().numpy())
                lp.append(lp_.gather(1, y[:, None])[:, 0].cpu().numpy())
            row[tn] = (float(np.concatenate(hit).mean()), float(np.concatenate(lp).mean()))
        res[label] = row
        AB.clear()
        print(f"[{label}] {time.time() - t0:.0f}s: " + " ".join(f"{row[t][0]:.2f}" for t in names), flush=True)
    print("\nTop-1 accuracy. Each row is a task, each column an intervention:")
    for i, (l, _) in enumerate(SET):
        print(f"  c{i:<2d} = {l}")
    print(f"{'task':40s} " + " ".join(f"{'c' + str(i):>5s}" for i in range(len(SET))))
    for tn in names:
        print(f"{tn:40s} " + " ".join(f"{res[l][tn][0]:5.2f}" for l, _ in SET))
    print("\nMean log p of the right token:")
    print(f"{'task':40s} " + " ".join(f"{'c' + str(i):>5s}" for i in range(len(SET))))
    for tn in names:
        print(f"{tn:40s} " + " ".join(f"{res[l][tn][1]:5.1f}" for l, _ in SET))
    (Path(a.out) / "probe.json").write_text(json.dumps(res, indent=0), encoding="utf-8")
    print("done", flush=True)


def auc(score, y):
    y = np.asarray(y, dtype=bool)
    if y.sum() == 0 or (~y).sum() == 0:
        return float("nan")
    r = np.argsort(np.argsort(score)) + 1
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def bigram_seen(x):
    seen, y = set(), np.zeros(len(x), dtype=bool)
    for t in range(1, len(x)):
        k = (int(x[t - 1]), int(x[t]))
        y[t] = k in seen
        seen.add(k)
    return y


def next_seen(x):
    seen, y = set(), np.zeros(len(x), dtype=bool)
    for t in range(len(x) - 1):
        seen.add(int(x[t]))
        y[t] = int(x[t + 1]) in seen
    return y


def pr(cov):
    if DEV["d"].type == "mps":
        cov = cov.cpu().double()
    v = torch.linalg.eigvalsh(cov).clamp(min=0)
    return float(v.sum() ** 2 / v.pow(2).sum().clamp(min=1e-30))


def head_behaviour(q, k, g, x, t0=32):
    """The read at t is a weighted sum over writes s <= t, with weight decay(t,s) * (q_t . k_s). Compare that with decay alone.
    selectivity: effective number of writes read, content weights vs decay alone. 1 = blind to content, a running average. Near 0 = a lookup.
    same_prev / same_cur: share of the weight on writes whose token s-1 / s equals token t, against the same share under decay alone."""
    T = q.shape[1]
    qh, kh = mq.l2norm(q[0]).transpose(0, 1), mq.l2norm(k[0]).transpose(0, 1)      # H, T, D
    sim = (qh @ kh.transpose(-1, -2)).abs()
    cum = g[0].transpose(0, 1).cumsum(-1)
    up = torch.ones(T, T, dtype=torch.bool, device=q.device).triu(1)
    d = (cum[:, :, None] - cum[:, None, :]).masked_fill(up, float("-inf")).exp()
    a = sim * d
    p = a / a.sum(-1, keepdim=True).clamp(min=1e-20)
    dd = d / d.sum(-1, keepdim=True).clamp(min=1e-20)
    hp = -(p * (p + 1e-20).log()).sum(-1)
    hd = -(dd * (dd + 1e-20).log()).sum(-1)
    x = torch.as_tensor(x, device=q.device)
    same = (x[:, None] == x[None, :])                # t, s: token s equals token t
    prev = torch.zeros_like(same)
    prev[:, 1:] = same[:, :-1]                       # t, s: token s-1 equals token t
    same[torch.arange(T), torch.arange(T)] = False   # reading oneself is not a match
    out = dict(sel=(hp - hd).exp()[:, t0:].mean(-1), same_cur=(p * same)[:, t0:].sum(-1).mean(-1), same_cur0=(dd * same)[:, t0:].sum(-1).mean(-1),
               same_prev=(p * prev)[:, t0:].sum(-1).mean(-1), same_prev0=(dd * prev)[:, t0:].sum(-1).mean(-1))
    return {n_: v.float().cpu().numpy() for n_, v in out.items()}


def memory(m, td, a):
    cfg = m.config
    full, lin = layer_lists(m)
    Hl, Dk, Dv = cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim
    Kd = cfg.linear_num_key_heads * Dk
    Vd = Hl * Dv
    eps = cfg.rms_norm_eps
    dt, dev = float_dev(), DEV["d"]
    taps = {}
    for li in lin:
        w = m.model.layers[li].linear_attn.conv1d.weight.detach().squeeze(1).cpu() ** 2
        def share(e, nh):
            e = e.reshape(nh, -1, e.shape[-1]).sum(1)
            return (e / e.sum(-1, keepdim=True)).numpy()
        taps[li] = dict(q=share(w[:Kd], Hl), k=share(w[Kd:2 * Kd], Hl), v=share(w[2 * Kd:2 * Kd + Vd], Hl))
    print("Conv taps, mean energy share over heads (t-3, t-2, t-1, t), by layer:")
    for li in lin:
        print(f"layer {li + 1:2d} Q {np.round(taps[li]['q'].mean(0), 2)} K {np.round(taps[li]['k'].mean(0), 2)} V {np.round(taps[li]['v'].mean(0), 2)}")
    allq = np.concatenate([taps[li]["q"] for li in lin]).mean(0)
    allk = np.concatenate([taps[li]["k"] for li in lin]).mean(0)
    allv = np.concatenate([taps[li]["v"] for li in lin]).mean(0)
    print(f"all layers: Q {np.round(allq, 3)} K {np.round(allk, 3)} V {np.round(allv, 3)}", flush=True)
    out = {}
    for name, rows, longs in (("math solutions", td["math"][:40], td["finemath_long"]), ("finemath", td["finemath"][:30], td["finemath_long"]), ("fineweb-edu", td["fineweb"][:30], td["fineweb_long"])):
        S = {li: dict(q=torch.zeros(Hl, Dk, Dk, dtype=dt, device=dev), k=torch.zeros(Hl, Dk, Dk, dtype=dt, device=dev), v=torch.zeros(Hl, Dv, Dv, dtype=dt, device=dev),
                      mq=torch.zeros(Hl, Dk, dtype=dt, device=dev), mk=torch.zeros(Hl, Dk, dtype=dt, device=dev), mv=torch.zeros(Hl, Dv, dtype=dt, device=dev),
                      aq=torch.zeros(Hl, device=dev), ak=torch.zeros(Hl, device=dev), av=torch.zeros(Hl, device=dev), g=0, b=0, n=0, rms=[], beh=[]) for li in lin}
        CURX = {}

        def fn_kernel(li, q, k, v, g, b):
            s = S[li]
            for nm, x in (("q", q), ("k", k), ("v", v)):
                f = x[0].to(dt)
                s[nm] += torch.einsum("thi,thj->hij", f, f)
                s["m" + nm] += f.sum(0)
                # dims in use by one token: (L1/L2)^2. A dense vector has about D, a one-hot has 1.
                s["a" + nm] += ((x[0].abs().sum(-1) ** 2) / x[0].pow(2).sum(-1).clamp(min=1e-20)).sum(0).float()
            s["g"] = s["g"] + g[0].sum(0).detach()
            s["b"] = s["b"] + b[0].sum(0).detach()
            s["n"] += g.shape[1]
            if q.shape[1] > 64:
                s["beh"].append(head_behaviour(q, k, g, CURX["x"]))

        def fn_mem(li, read, st):
            S[li]["rms"].append(read[0].pow(2).mean(-1).sqrt().float().cpu().numpy())    # T, H

        collect(fn_kernel=fn_kernel, fn_mem=fn_mem)
        lab_b, lab_n = [], []
        for x, _ in rows:
            CURX["x"] = x
            hidden(m, x)
            lab_b.append(bigram_seen(x))
            lab_n.append(next_seen(x))
        stop()
        lab_b, lab_n = np.concatenate(lab_b), np.concatenate(lab_n)
        # how full is the 128 x 128 state at the end of a long window
        St = {li: [] for li in lin}

        def fn_mem2(li, read, st):
            sv = torch.linalg.svdvals((st[0].cpu() if DEV["d"].type == "mps" else st[0]).float()).cpu()
            St[li].append(sv)

        collect(fn_mem=fn_mem2)
        COL["want_state"] = True
        for x, _ in longs:
            hidden(m, x)
        stop()
        print(f"\n===== {name}: {sum(len(x) for x, _ in rows)} tokens, base rates: bigram seen before {lab_b.mean():.3f}, next token seen before {lab_n.mean():.3f}, state over {len(longs)} windows of {len(longs[0][0])} =====")
        print("Read scale. The gated norm divides by sqrt(var + eps), eps=%g. rho = var/(var+eps): near 1 the read's size is erased, near 0 it survives." % eps)
        print("layer | read rms p10 p50 p90 | mean rho | AUC of read size for 'bigram seen before': median best | same for 'next token seen before': median best")
        recs = {}
        for li in lin:
            s = S[li]
            rms = np.concatenate(s["rms"], 0)
            var = rms ** 2
            rho = float((var / (var + eps)).mean())
            au_b = [auc(rms[:, h], lab_b) for h in range(Hl)]
            au_n = [auc(rms[:, h], lab_n) for h in range(Hl)]
            print(f"{li + 1:5d} | {np.percentile(rms, 10):.2e} {np.percentile(rms, 50):.2e} {np.percentile(rms, 90):.2e} | {rho:.3f} | {np.nanmedian(au_b):.3f} {np.nanmax(au_b):.3f} | {np.nanmedian(au_n):.3f} {np.nanmax(au_n):.3f}", flush=True)
            g = (s["g"] / s["n"]).float()
            b = (s["b"] / s["n"]).float()
            hl = (LN2 / (-g).clamp(min=1e-9)).cpu().numpy()
            items = (b / (1 - g.exp()).clamp(min=1e-9)).cpu().numpy()
            sv = torch.stack(St[li]).mean(0) if St[li] else None     # windows, H, Dk -> H, Dk
            s_pr = (sv.pow(2).sum(-1) ** 2 / sv.pow(4).sum(-1).clamp(min=1e-30)).numpy()
            cum = (sv.pow(2) / sv.pow(2).sum(-1, keepdim=True).clamp(min=1e-30)).cumsum(-1)
            s_90 = (cum < 0.9).sum(-1).numpy() + 1
            rest = sv[:, 1:]                                         # what is left after the common direction
            s_pr1 = (rest.pow(2).sum(-1) ** 2 / rest.pow(4).sum(-1).clamp(min=1e-30)).numpy()
            s_top = (sv[:, 0] ** 2 / sv.pow(2).sum(-1).clamp(min=1e-30)).numpy()
            N = s["n"]

            def cpr(nm):
                out_ = []
                for h in range(Hl):
                    mean = s["m" + nm][h] / N
                    out_.append(pr(s[nm][h] / N - torch.outer(mean, mean)))
                return np.array(out_)

            beh = {n_: np.mean([b_[n_] for b_ in s["beh"]], 0) for n_ in s["beh"][0]}
            recs[li] = dict(hl=hl, beta=b.cpu().numpy(), items=items, rho=(var / (var + eps)).mean(0), read=np.median(rms, 0),
                            pq=np.array([pr(s["q"][h]) for h in range(Hl)]), pk=np.array([pr(s["k"][h]) for h in range(Hl)]), pv=np.array([pr(s["v"][h]) for h in range(Hl)]),
                            cq=cpr("q"), ck=cpr("k"), cv=cpr("v"), aq=(s["aq"] / N).cpu().numpy(), ak=(s["ak"] / N).cpu().numpy(), av=(s["av"] / N).cpu().numpy(),
                            s_pr=s_pr, s_90=s_90, s_pr1=s_pr1, s_top=s_top, auc_b=np.array(au_b), auc_n=np.array(au_n), **beh)
        A = {k: np.concatenate([recs[li][k] for li in lin]) for k in recs[lin[0]]}
        print("\nBy head time scale (half-life in tokens), over all linear layers:")
        print("bucket       heads | items held | PR of Q K V | PR after centring Q K V | dims used per token Q K V | state: top share, PR, PR without the top | beta | rho | AUC bigram")
        ranges = ((0, 1), (1, 2), (2, 4), (4, 8), (8, 16), (16, 32), (32, 64), (64, 128), (128, 512), (512, 1e12))
        for lo, hi in ranges:
            mk = (A["hl"] >= lo) & (A["hl"] < hi)
            if mk.sum():
                print(f"[{lo:>4g},{hi:>6g}) {int(mk.sum()):5d} | {A['items'][mk].mean():8.1f} | {A['pq'][mk].mean():5.1f} {A['pk'][mk].mean():5.1f} {A['pv'][mk].mean():5.1f} | {A['cq'][mk].mean():5.1f} {A['ck'][mk].mean():5.1f} {A['cv'][mk].mean():5.1f} | {A['aq'][mk].mean():5.1f} {A['ak'][mk].mean():5.1f} {A['av'][mk].mean():5.1f} | {A['s_top'][mk].mean():.3f} {A['s_pr'][mk].mean():5.1f} {A['s_pr1'][mk].mean():5.1f} | {A['beta'][mk].mean():.2f} | {A['rho'][mk].mean():.3f} | {np.nanmean(A['auc_b'][mk]):.3f}")
        print("\nWhat a head reads. selectivity: writes read with content weights / with decay alone (1 = a running average, small = a lookup).")
        print("same token: share of read weight on writes whose token s (or s-1) equals token t, and the same share under decay alone.")
        print("bucket       heads | selectivity median, p10, p90 | same s: content, decay only, ratio | same s-1: content, decay only, ratio")
        for lo, hi in ranges:
            mk = (A["hl"] >= lo) & (A["hl"] < hi)
            if mk.sum():
                print(f"[{lo:>4g},{hi:>6g}) {int(mk.sum()):5d} | {np.median(A['sel'][mk]):.3f} {np.percentile(A['sel'][mk], 10):.3f} {np.percentile(A['sel'][mk], 90):.3f} | {A['same_cur'][mk].mean():.4f} {A['same_cur0'][mk].mean():.4f} {A['same_cur'][mk].mean() / max(A['same_cur0'][mk].mean(), 1e-9):5.2f} | {A['same_prev'][mk].mean():.4f} {A['same_prev0'][mk].mean():.4f} {A['same_prev'][mk].mean() / max(A['same_prev0'][mk].mean(), 1e-9):5.2f}")
        print("\nselectivity by layer: median, min, heads under 0.5 | same-token ratio at s, at s-1")
        for li in lin:
            r_ = recs[li]
            print(f"{li + 1:5d} | {np.median(r_['sel']):.3f} {r_['sel'].min():.3f} {int((r_['sel'] < 0.5).sum()):2d} | {r_['same_cur'].mean() / max(r_['same_cur0'].mean(), 1e-9):5.2f} {r_['same_prev'].mean() / max(r_['same_prev0'].mean(), 1e-9):5.2f}")
        print("\nPer layer: heads with half-life <2, 2-32, >=32 | head types by peak tap: K(t-1)V(t-1), K(t-1)V(t), K(t)V(t), other")
        tp = []
        for li in lin:
            hl = recs[li]["hl"]
            kp, vp = taps[li]["k"].argmax(1), taps[li]["v"].argmax(1)
            a_, b_, c_ = ((kp == 2) & (vp == 2)).sum(), ((kp == 2) & (vp == 3)).sum(), ((kp == 3) & (vp == 3)).sum()
            print(f"{li + 1:5d} | {int((hl < 2).sum()):2d} {int(((hl >= 2) & (hl < 32)).sum()):2d} {int((hl >= 32).sum()):2d} | {a_:2d} {b_:2d} {c_:2d} {Hl - a_ - b_ - c_:2d}")
            tp.append(np.stack([kp, vp, taps[li]["q"].argmax(1)], 1))
        tp = np.concatenate(tp)
        print("\nHead type against time scale (counts). Rows: K peak tap, V peak tap. Columns: half-life <2, 2-32, >=32.")
        for kk, vv, nm in ((2, 2, "K(t-1) V(t-1)  delayed write"), (2, 3, "K(t-1) V(t)    what followed this token"), (3, 3, "K(t) V(t)      immediate write"), (3, 2, "K(t) V(t-1)    what preceded this token")):
            mk = (tp[:, 0] == kk) & (tp[:, 1] == vv)
            print(f"{nm:42s} {int((mk & (A['hl'] < 2)).sum()):4d} {int((mk & (A['hl'] >= 2) & (A['hl'] < 32)).sum()):4d} {int((mk & (A['hl'] >= 32)).sum()):4d}")
        out[name] = {str(li): {k: np.asarray(v).tolist() for k, v in recs[li].items()} for li in lin}
        (Path(a.out) / "memory.json").write_text(json.dumps(dict(sets=out, taps={str(li): {k: v.tolist() for k, v in taps[li].items()} for li in lin})), encoding="utf-8")
    print("done", flush=True)


def ridge_acc(Xtr, ytr, Xte, yte, classes):
    mu, sd = Xtr.mean(0, keepdim=True), Xtr.std(0, keepdim=True).clamp(min=1e-6)
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    Y = torch.zeros(len(ytr), classes, dtype=torch.float64)
    Y[torch.arange(len(ytr)), ytr] = 1
    Y = Y - Y.mean(0, keepdim=True)
    n = len(Xtr)
    cut = int(n * 0.8)
    best, best_l = -1, None
    for lam in (1e-1, 1, 10, 100, 1000, 10000):
        A = Xtr[:cut].T @ Xtr[:cut] + lam * torch.eye(Xtr.shape[1], dtype=torch.float64)
        w = torch.linalg.solve(A, Xtr[:cut].T @ Y[:cut])
        acc = float(((Xtr[cut:] @ w).argmax(1) == ytr[cut:]).float().mean())
        if acc > best:
            best, best_l = acc, lam
    A = Xtr.T @ Xtr + best_l * torch.eye(Xtr.shape[1], dtype=torch.float64)
    w = torch.linalg.solve(A, Xtr.T @ Y)
    return float(((Xte @ w).argmax(1) == yte).float().mean())


def carry(m, td, a):
    L = len(m.model.layers)
    buf = {}

    def fn_read(i, which, x, out):
        if which == 0:
            buf[i] = x[0]

    W = m.lm_head.weight.detach()
    # 1. place value: at a digit inside a number, does the stream know how far into the number it is?
    X, Y, G = {i: [] for i in range(L)}, [], []
    collect(fn_read=fn_read)
    rows = td["math"] + td["finemath"]
    for doc, (x, _) in enumerate(rows):
        isd = td["cls"][x] == 1
        run = np.zeros(len(x), dtype=np.int64)
        for t in range(1, len(x)):
            run[t] = run[t - 1] + 1 if (isd[t] and isd[t - 1]) else 0
        ends = np.zeros(len(x), dtype=bool)
        keep = []
        i = 0
        while i < len(x):
            if isd[i]:
                j = i
                while j + 1 < len(x) and isd[j + 1]:
                    j += 1
                if j - i + 1 >= 2:
                    keep.extend(range(i, j + 1))
                i = j + 1
            else:
                i += 1
        if not keep:
            continue
        hidden(m, x)
        idx = torch.tensor(keep, device=DEV["d"])
        for li in range(L):
            X[li].append(buf[li][idx].float().cpu())
        Y.append(torch.tensor(np.minimum(run[keep], 4)))
        G.append(torch.full((len(keep),), doc))
    stop()
    y, g = torch.cat(Y), torch.cat(G)
    te = g % 5 == 0
    print(f"Place value: {len(y)} digits inside numbers of 2+ digits, classes {torch.bincount(y).tolist()}, majority {torch.bincount(y).max().item() / len(y):.3f}")
    print("layer (stream entering it) | accuracy of a linear read of 'index in the number'", flush=True)
    res = {}
    for li in (0, 1, 2, 3, 4, 6, 8, 12, 16, 20, 23):
        xx = torch.cat(X[li]).double()
        acc = ridge_acc(xx[~te], y[~te], xx[te], y[te], 5)
        res[f"place{li}"] = acc
        print(f"{li + 1:5d} | {acc:.3f}", flush=True)
    # 2. carry: when about to write a digit of a sum, does the stream know the carry coming into it?
    X, Y, G, hits = {i: [] for i in range(L)}, [], [], []
    collect(fn_read=fn_read)
    for doc, (toks, items) in enumerate(td["carry"]):
        if not items:
            continue
        hh = hidden(m, toks)
        idx = torch.tensor([p for p, _ in items], device=DEV["d"])
        for li in range(L):
            X[li].append(buf[li][idx].float().cpu())
        Y.append(torch.tensor([c_ for _, c_ in items]))
        G.append(torch.full((len(items),), doc))
        tgt = torch.tensor([toks[p + 1] for p, _ in items], device=DEV["d"])
        hits.append((((hh[idx] @ W.T).argmax(1)) == tgt).float().cpu())
    stop()
    y, g = torch.cat(Y), torch.cat(G)
    te = g % 5 == 0
    print(f"\nCarry: {len(y)} digits of 3-digit sums, carry share {y.float().mean():.3f}, model's own next-digit accuracy {torch.cat(hits).mean():.3f}")
    print("layer (stream entering it) | accuracy of a linear read of 'carry into the next digit'", flush=True)
    for li in (0, 3, 7, 11, 13, 15, 17, 19, 21, 22, 23):
        xx = torch.cat(X[li]).double()
        acc = ridge_acc(xx[~te], y[~te], xx[te], y[te], 2)
        res[f"carry{li}"] = acc
        print(f"{li + 1:5d} | {acc:.3f}", flush=True)
    (Path(a.out) / "carry.json").write_text(json.dumps(res), encoding="utf-8")
    print("done", flush=True)


def stream(m, td, a):
    """How much does each write speak to the head directly? The final stream is the embedding plus every write, so one write can be
    taken out of the final sum alone, leaving all later layers as they computed it. Compare with removing it for real in `price`."""
    W = m.lm_head.weight.detach()
    L = len(m.model.layers)
    for name, rows in (("math solutions", td["math"][:30]), ("finemath", td["finemath"][:20]), ("fineweb-edu", td["fineweb"][:20])):
        writes = {}

        def fn_write(i, kind, out):
            writes[(i, kind)] = out[0]

        keys = [(i, k) for i in range(L) for k in ("mixer", "mlp")]
        share = {k: 0.0 for k in keys}
        share["emb"] = 0.0
        rms = {k: 0.0 for k in keys}
        kl = {k: 0.0 for k in keys}
        kl["emb"] = 0.0
        kc = {k: np.zeros(4) for k in keys}
        nc = np.zeros(4)
        n, energy, worst = 0, 0.0, 0.0
        rng = np.random.default_rng(3)
        for x, s in rows:
            collect(fn_write=fn_write)
            hh = hidden(m, x)
            stop()
            ids = torch.as_tensor(x, device=hh.device)
            emb = m.model.embed_tokens(ids)
            total = emb + sum(writes[k] for k in keys)
            worst = max(worst, float((m.model.norm(total) - hh).abs().max()))
            cand = np.arange(max(s - 1, 0), len(x) - 1)
            pos = torch.as_tensor(rng.choice(cand, min(64, len(cand)), replace=False), device=hh.device)
            b = torch.log_softmax(hh[pos] @ W.T, -1)
            cl = torch.as_tensor(td["cls"][x[pos.cpu().numpy() + 1]], device=hh.device)
            for j in range(4):
                nc[j] += int((cl == j).sum())
            t = total[pos]
            energy += float((t * t).sum())
            share["emb"] += float((emb[pos] * t).sum())
            lp = torch.log_softmax(m.model.norm(t - emb[pos]) @ W.T, -1)
            kl["emb"] += float((b.exp() * (b - lp)).sum())
            for k in keys:
                w = writes[k][pos]
                share[k] += float((w * t).sum())
                rms[k] += float(w.pow(2).sum())
                lp = torch.log_softmax(m.model.norm(t - w) @ W.T, -1)
                per = (b.exp() * (b - lp)).sum(-1)
                kl[k] += float(per.sum())
                for j in range(4):
                    kc[k][j] += float(per[cl == j].sum())
            n += len(pos)
        print(f"\n===== {name}: {n} tokens. Check, norm(embedding + all writes) vs final stream, max diff {worst:.4f} =====")
        print(f"embedding: share of the final stream {share['emb'] / energy:+.3f}, KL if taken out of the final sum {kl['emb'] / n:.3f}")
        print("layer type | mixer: rms, share of final stream, direct KL | mlp: rms, share, direct KL | direct KL of the mlp by next class: space digit word symbol")
        for i in range(L):
            km, kp = (i, "mixer"), (i, "mlp")
            t = "full" if m.model.layers[i].block_type == "full_attention" else "line"
            print(f"{i + 1:3d} {t} | {math.sqrt(rms[km] / n / 1024):.3f} {share[km] / energy:+.3f} {kl[km] / n:6.3f} | {math.sqrt(rms[kp] / n / 1024):.3f} {share[kp] / energy:+.3f} {kl[kp] / n:6.3f} | " + " ".join(f"{v:5.2f}" for v in kc[kp] / np.maximum(nc, 1)), flush=True)
    print("done", flush=True)


def check(m, td, a):
    W = m.lm_head.weight.detach()
    x, _ = td["math"][0]
    t0 = time.time()
    h = hidden(m, x)
    print(f"hidden ok {tuple(h.shape)} {time.time() - t0:.2f}s")
    t0 = time.time()
    hidden(m, x)
    print(f"second forward {time.time() - t0:.2f}s = {len(x) / (time.time() - t0 + 1e-9):.0f} tokens/s")
    with torch.inference_mode():
        ref = m(input_ids=torch.as_tensor(x, device=DEV["d"])[None], use_cache=False).logits[0]
    print(f"logits vs tied head, max diff {float((h @ W.T - ref).abs().max()):.4f}")
    def changed(ab):
        AB.clear()
        AB.update(ab)
        o = hidden(m, x)
        AB.clear()
        return float((o - h).abs().max())
    for name, ab in (("conv_now", {"conv_now": 1}), ("skip_full", {"skip_full": layer_lists(m)[0]}), ("skip_linear", {"skip_linear": layer_lists(m)[1]}), ("rope_off", {"rope_off": 1}), ("reach", {"reach": 8})):
        print(f"{name} changes output by {changed(ab):.3f}")
    print(f"cleared AB restores output, diff {float((hidden(m, x) - h).abs().max()):.5f}")
    print("done", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("section", choices=["check", "memory", "probe", "carry", "stream", "price"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--out", default="results")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--price-sets", default="math,finemath,fineweb")
    a = ap.parse_args()
    a.price_sets = a.price_sets.split(",")
    Path(a.out).mkdir(parents=True, exist_ok=True)
    td = load_testdata(a.quick)
    m = load(a.device, a.model)
    DEV["hidden"] = m.config.hidden_size
    print(f"device {a.device}, torch {torch.__version__}, model {a.model}", flush=True)
    with torch.inference_mode():
        {"check": check, "memory": memory, "probe": probe, "carry": carry, "stream": stream, "price": price}[a.section](m, td, a)
