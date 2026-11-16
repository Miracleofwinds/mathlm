# Channel-wise erase and write, with the stock scalar forget. Checks the chunked form against the per-token recursion:
# S_t = a_t (I - k_t (b_t * k_t)^T) S_{t-1} + k_t (w_t * v_t)^T ,  read o_t = S_t^T q_t
import time
import torch, torch.nn.functional as F
torch.set_default_dtype(torch.float64)   # precision of the check, not of the kernel

def l2(x): return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + 1e-6)

def recursion(q, k, v, g, b, w):
    B, T, H, Dk = k.shape; Dv = v.shape[-1]
    q, k = l2(q), l2(k); q = q * Dk ** -0.5
    S = torch.zeros(B, H, Dk, Dv); out = torch.zeros(B, T, H, Dv)
    for t in range(T):
        S = S * g[:, t].exp()[..., None, None]
        e, z = k[:, t] * b[:, t], v[:, t] * w[:, t]
        delta = z - (S * e[..., None]).sum(-2)
        S = S + k[:, t][..., None] * delta[..., None, :]
        out[:, t] = (S * q[:, t][..., None]).sum(-2)
    return out

def chunked(q, k, v, g, b, w, chunk=64):
    B, T, H, Dk = k.shape; Dv = v.shape[-1]
    q, k, v, b, w, g = [x.transpose(1, 2) for x in (q, k, v, b, w, g)]
    q, k = l2(q), l2(k); q = q * Dk ** -0.5
    pad = (chunk - T % chunk) % chunk
    q, k, v, b, w = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v, b, w)); g = F.pad(g, (0, pad))
    # the only change from the stock kernel: k_beta and v_beta use a gate per dimension, not one scalar
    e, z = k * b, v * w
    q, k, e, z = [x.reshape(B, H, -1, chunk, x.shape[-1]) for x in (q, k, e, z)]
    g = g.reshape(B, H, -1, chunk)
    upper = torch.ones(chunk, chunk, dtype=torch.bool).triu(1)
    cum = g.cumsum(3)
    pair = (cum.unsqueeze(4) - cum.unsqueeze(3)).masked_fill(upper, float("-inf")).exp()
    sys_ = (e @ k.transpose(-1, -2)) * pair
    intra = (q @ k.transpose(-1, -2)) * pair
    new = torch.linalg.solve_triangular(sys_, z, upper=False, unitriangular=True)
    kc = torch.linalg.solve_triangular(sys_, e * cum.exp().unsqueeze(-1), upper=False, unitriangular=True)
    S = torch.zeros(B, H, Dk, Dv); out = torch.zeros_like(new)
    q = q * cum.exp().unsqueeze(-1)
    k = k * (cum[..., -1:] - cum).exp().unsqueeze(-1)
    cd = cum[..., -1].exp()[..., None, None]
    for i in range(q.shape[2]):
        vn = new[:, :, i] - kc[:, :, i] @ S
        out[:, :, i] = q[:, :, i] @ S + intra[:, :, i] @ vn
        S = S * cd[:, :, i] + k[:, :, i].transpose(-1, -2) @ vn
    return out.reshape(B, H, -1, Dv)[:, :, :T].transpose(1, 2)

torch.manual_seed(0)
B, T, H, Dk, Dv = 2, 150, 4, 32, 24
q, k, v = torch.randn(B, T, H, Dk), torch.randn(B, T, H, Dk), torch.randn(B, T, H, Dv)
g = -torch.rand(B, T, H) * 0.5
for name, b, w in (("scalar gates (stock GDN)", None, None), ("channel-wise erase and write", torch.rand(B, T, H, Dk), torch.rand(B, T, H, Dv))):
    if b is None:
        s = torch.rand(B, T, H, 1); b, w = s.expand(-1, -1, -1, Dk), s.expand(-1, -1, -1, Dv)
    r = recursion(q, k, v, g, b, w)
    for c in (16, 64):
        o = chunked(q, k, v, g, b, w, c)
        print(f"{name:32s} chunk {c:3d}: max |chunked - recursion| = {float((o - r).abs().max()):.2e}, read rms {float(r.pow(2).mean().sqrt()):.3f}")
