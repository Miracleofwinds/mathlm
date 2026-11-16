"""Unit checks for the chunked losses. Run: python -m tests.test_losses (or pytest)."""
import torch
import torch.nn.functional as F

from mathlm.losses import KD_LOSSES, chunked_cross_entropy, chunked_divergence, chunked_kd_loss, kd_terms, token_divergence


def test_chunked_ce_matches_full():
    torch.manual_seed(0)
    N, H, V = 37, 16, 101
    hidden = torch.randn(N, H, requires_grad=True)
    w = torch.randn(V, H, requires_grad=True)
    tgt = torch.randint(0, V, (N,))
    tgt[::5] = -100
    ls, n = chunked_cross_entropy(hidden, w, tgt, chunk_size=8)
    ref = F.cross_entropy(hidden @ w.T, tgt, ignore_index=-100, reduction="sum")
    assert torch.allclose(ls, ref, atol=1e-5), (ls, ref)
    assert int(n) == int((tgt != -100).sum())
    (ls / n).backward()
    g_chunk = hidden.grad.clone()
    hidden.grad = None
    (ref / n).backward()
    assert torch.allclose(g_chunk, hidden.grad, atol=1e-5)


def test_checkpoint_changes_nothing():
    torch.manual_seed(0)
    hidden = torch.randn(37, 16, requires_grad=True)
    w = torch.randn(101, 16, requires_grad=True)
    tgt = torch.randint(0, 101, (37,))
    seen = []
    for checkpointed in (False, True):
        hidden.grad, w.grad = None, None
        ls, _ = chunked_cross_entropy(hidden, w, tgt, chunk_size=8, checkpointed=checkpointed)
        ls.backward()
        seen.append((ls.item(), hidden.grad.clone(), w.grad.clone()))
    assert seen[0][0] == seen[1][0]
    assert torch.equal(seen[0][1], seen[1][1]) and torch.equal(seen[0][2], seen[1][2])


def test_fused_matches_autograd():
    """A table tied to the inputs, ignored positions and two accumulated micro-batches, as in training. Against the plain chunked CE."""
    V = 101

    def run(fused, autocast):
        torch.manual_seed(0)
        table = torch.nn.Parameter(torch.randn(V, 16))
        layer = torch.nn.Linear(16, 16)
        kept = []
        for _ in range(2):
            ids, tgt = torch.randint(0, V, (37,)), torch.randint(0, V, (37,))
            tgt[::5] = -100
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
                h = layer(F.embedding(ids, table))
                with torch.autograd.graph.saved_tensors_hooks(lambda t: kept.append(tuple(t.shape)) or t, lambda t: t):
                    ls, n = chunked_cross_entropy(h, table, tgt, chunk_size=8, fused=fused)
            (ls / n).backward()
        return (ls / n).item(), table.grad, layer.weight.grad, kept

    for autocast, loss_tolerance, grad_tolerance in ((False, 1e-5, 1e-5), (True, 0.1, 0.02)):     # bf16 rounds at about 0.4%
        plain, fused = run(False, autocast), run(True, autocast)
        assert abs(plain[0] - fused[0]) < loss_tolerance, (autocast, plain[0], fused[0])
        for a, b in zip(plain[1:3], fused[1:3]):
            assert (a - b).norm() / a.norm() < grad_tolerance, (autocast, ((a - b).norm() / a.norm()).item())
        assert (8, V) in plain[3], "the plain CE keeps each chunk's log-probabilities"
        assert not any(V in shape for shape in fused[3]), fused[3]

    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):      # evaluation: no gradients to finish, and a sum in fp32
        ls, _ = chunked_cross_entropy(torch.randn(37, 16), torch.randn(V, 16), torch.randint(0, V, (37,)), chunk_size=8, fused=True)
    assert ls.dtype == torch.float32


def test_divergences():
    torch.manual_seed(0)
    s = torch.randn(5, 50)
    t = torch.randn(5, 50)
    rkl = token_divergence(s, t, "reverse_kl")
    fkl = token_divergence(s, t, "forward_kl")
    jsd = token_divergence(s, t, "jsd")
    assert (rkl >= 0).all() and (fkl >= 0).all() and (jsd >= 0).all()
    assert torch.allclose(token_divergence(s, s, "reverse_kl"), torch.zeros(5), atol=1e-6)
    assert torch.allclose(token_divergence(s, s, "jsd"), torch.zeros(5), atol=1e-6)
    # reverse KL against torch's reference: KL(student || teacher) = sum p_s (log p_s - log p_t)
    ref = F.kl_div(F.log_softmax(t, -1), F.log_softmax(s, -1), log_target=True, reduction="none").sum(-1)
    assert torch.allclose(rkl, ref, atol=1e-5)
    # JSD with beta=0.5 is symmetric
    assert torch.allclose(token_divergence(s, t, "jsd"), token_divergence(t, s, "jsd"), atol=1e-5)
    # sampled estimator: value equals log p_s(x) - log p_t(x); gradient is value * grad log p_s(x)
    s2 = s.clone().requires_grad_(True)
    x = torch.randint(0, 50, (5,))
    v = token_divergence(s2, t, "sampled_reverse_kl", sampled_tokens=x)
    lsx = F.log_softmax(s2, -1).gather(-1, x[:, None]).squeeze(-1)
    ltx = F.log_softmax(t, -1).gather(-1, x[:, None]).squeeze(-1)
    assert torch.allclose(v, (lsx - ltx).detach(), atol=1e-6)
    v.sum().backward()
    g_est = s2.grad.clone()
    s3 = s.clone().requires_grad_(True)
    ((lsx - ltx).detach() * F.log_softmax(s3, -1).gather(-1, x[:, None]).squeeze(-1)).sum().backward()
    assert torch.allclose(g_est, s3.grad, atol=1e-6)


def test_chunked_divergence_matches_dense():
    torch.manual_seed(0)
    N, Hs, Ht, V = 23, 8, 12, 64
    hs = torch.randn(N, Hs, requires_grad=True)
    ht = torch.randn(N, Ht)
    ws = torch.randn(V, Hs, requires_grad=True)
    wt = torch.randn(V, Ht)
    for kind in ("reverse_kl", "forward_kl", "jsd"):
        total = chunked_divergence(hs, ws, ht, wt, kind, chunk_size=7)
        ref = token_divergence(hs @ ws.T, ht @ wt.T, kind).sum()
        assert torch.allclose(total, ref, atol=1e-4), (kind, total, ref)
        total.backward()
        g = hs.grad.clone()
        hs.grad = None
        ref.backward()
        assert torch.allclose(g, hs.grad, atol=1e-4), kind
        hs.grad = None


def kd_case(n: int = 9, V: int = 40, k: int = 5, seed: int = 0):
    """Student logits (float64) and a teacher distribution stored as score_teacher stores it: top-k log-probabilities, the log
    of the rest, and positions 2 and 6 hard (a one-hot target in the same arrays)."""
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(n, V, generator=g, dtype=torch.float64) * 2
    p = torch.softmax(torch.randn(n, V, generator=g, dtype=torch.float64) * 3, -1)
    top_p, top_ids = p.topk(k, -1)
    tok = torch.randint(0, V, (n,), generator=g)
    hard = torch.zeros(n, dtype=torch.bool)
    hard[[2, 6]] = True
    top_logp, log_rest = top_p.log().float(), p.scatter(1, top_ids, 0.0).sum(-1).log().float()
    top_ids[hard], top_logp[hard], log_rest[hard] = -1, float("-inf"), float("-inf")
    top_ids[hard, 0], top_logp[hard, 0] = tok[hard], 0.0
    return logits, tok, hard, top_ids, top_logp, log_rest


def binned(logits, tok, hard, top_ids, top_logp, log_rest):
    """Brute force: the k + 1 bins of both distributions from the full softmax, and both KLs between them."""
    q = torch.softmax(logits, -1)
    ce = -q.gather(1, tok[:, None]).squeeze(1).log()
    out = {"ce": ce, "fkl": ce.clone(), "rkl": ce.clone(), "Q": [], "P": []}
    for i in torch.nonzero(~hard).flatten().tolist():
        Q = torch.cat([q[i, top_ids[i]], (1 - q[i, top_ids[i]].sum())[None]])
        P = torch.cat([top_logp[i].double().exp(), log_rest[i].double().exp()[None]])
        out["fkl"][i], out["rkl"][i] = (P * (P / Q).log()).sum(), (Q * (Q / P).log()).sum()
    return out


def test_kd_terms_match_brute_force():
    case = kd_case()
    ce, fkl, rkl = kd_terms(*case)
    ref = binned(*case)
    for name, got in (("ce", ce), ("fkl", fkl), ("rkl", rkl)):
        assert torch.allclose(got, ref[name], rtol=1e-6, atol=1e-9), (name, got, ref[name])
    hard = case[2]
    assert torch.equal(fkl[hard], ce[hard]) and torch.equal(rkl[hard], ce[hard])
    assert (fkl[~hard] > 0).all() and (rkl[~hard] > 0).all()


def test_kd_gradients_are_the_closed_forms():
    logits, tok, hard, top_ids, top_logp, log_rest = kd_case()
    q = torch.softmax(logits, -1)
    onehot = F.one_hot(tok, q.size(1)).double()
    for j, name in enumerate(("ce", "fkl", "rkl")):
        z = logits.clone().requires_grad_()
        kd_terms(z, tok, hard, top_ids, top_logp, log_rest)[j].sum().backward()
        want = q - onehot                                               # ce, and every loss at a hard position
        for i in torch.nonzero(~hard).flatten().tolist():
            if name == "ce":
                continue
            ids, P = top_ids[i], top_logp[i].double().exp()
            P_rest, Q_rest = log_rest[i].double().exp(), 1 - q[i, ids].sum()
            if name == "fkl":                                           # q - p listed, q (1 - P_rest / Q_rest) elsewhere
                want[i] = q[i] * (1 - P_rest / Q_rest)
                want[i, ids] = q[i, ids] - P
            else:                                                       # q (log(Q_b / P_b) - rkl) in every bin b
                l_listed, l_rest = (q[i, ids] / P).log(), (Q_rest / P_rest).log()
                L = (q[i, ids] * l_listed).sum() + Q_rest * l_rest
                want[i] = q[i] * (l_rest - L)
                want[i, ids] = q[i, ids] * (l_listed - L)
        assert torch.allclose(z.grad, want, rtol=1e-5, atol=1e-8), (name, (z.grad - want).abs().max())


def test_kd_is_zero_when_the_student_is_the_teacher():
    logits, tok, hard, top_ids, top_logp, log_rest = kd_case()
    p = torch.softmax(torch.randn(*logits.shape, generator=torch.Generator().manual_seed(1), dtype=torch.float64) * 3, -1)
    top_p, ids = p.topk(top_ids.size(1), -1)
    z = p.log().requires_grad_()
    keep = ~hard
    _, fkl, rkl = kd_terms(z, tok, hard, ids, top_p.log().float(), p.scatter(1, ids, 0.0).sum(-1).log().float())
    assert fkl[keep].abs().max() < 1e-6 and rkl[keep].abs().max() < 1e-6
    (fkl[keep].sum() + rkl[keep].sum()).backward()
    assert z.grad.abs().max() < 1e-6


def test_kd_rkl_stays_finite_where_the_teacher_has_no_mass():
    logits, tok, hard, top_ids, top_logp, log_rest = kd_case()
    top_logp[0, -1], log_rest[1] = float("-inf"), float("-inf")          # a listed bin and a rest bin with nothing in them
    z = logits.clone().requires_grad_()
    ce, fkl, rkl = kd_terms(z, tok, hard, top_ids, top_logp, log_rest, logp_floor=-30.0)
    assert torch.isfinite(torch.stack([ce, fkl, rkl])).all()
    (fkl.sum() + rkl.sum()).backward()
    assert torch.isfinite(z.grad).all()


def test_chunked_kd_loss_matches_unchunked():
    torch.manual_seed(0)
    _, tok, hard, top_ids, top_logp, log_rest = kd_case(n=23, V=50)
    hidden = torch.randn(23, 16, requires_grad=True)
    w = torch.randn(50, 16, requires_grad=True)
    for loss in KD_LOSSES:
        total = chunked_kd_loss(hidden, w, tok, hard, top_ids, top_logp, log_rest, loss=loss, chunk_size=7)
        ref = [t.sum() for t in kd_terms((hidden @ w.T).float(), tok, hard, top_ids, top_logp, log_rest)]
        assert torch.allclose(total[1:], torch.stack(ref).detach(), atol=1e-4), (loss, total, ref)
        assert torch.allclose(total[0], ref[KD_LOSSES.index(loss)], atol=1e-4)
        total[0].backward()
        g = hidden.grad.clone(), w.grad.clone()
        hidden.grad = w.grad = None
        ref[KD_LOSSES.index(loss)].backward()
        assert torch.allclose(g[0], hidden.grad, atol=1e-5) and torch.allclose(g[1], w.grad, atol=1e-5), loss
        hidden.grad = w.grad = None
    with torch.no_grad():
        assert torch.allclose(chunked_kd_loss(hidden, w, tok, hard, top_ids, top_logp, log_rest, "rkl", 5)[1:],
                              chunked_kd_loss(hidden, w, tok, hard, top_ids, top_logp, log_rest, "fkl", 23)[1:], atol=1e-4)


if __name__ == "__main__":
    test_chunked_ce_matches_full()
    test_checkpoint_changes_nothing()
    test_fused_matches_autograd()
    test_divergences()
    test_chunked_divergence_matches_dense()
    test_kd_terms_match_brute_force()
    test_kd_gradients_are_the_closed_forms()
    test_kd_is_zero_when_the_student_is_the_teacher()
    test_kd_rkl_stays_finite_where_the_teacher_has_no_mass()
    test_chunked_kd_loss_matches_unchunked()
    print("losses: all checks passed")
