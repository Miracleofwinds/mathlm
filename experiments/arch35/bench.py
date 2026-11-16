# Training speed of Qwen3.5 blocks on this machine. Random weights, no download, no dataset. Not patched by q35.py.
# On Windows, going over the card's memory does not fail: it pages to system RAM and the speed number means nothing.
# So memory is capped below the card's size, and a batch that does not fit is halved and retried.
import argparse
import functools
import gc
import importlib.util
import time

import torch
import torch.nn.functional as F
import transformers.models.qwen3_5.modeling_qwen3_5 as mq
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="cuda")
ap.add_argument("--quick", action="store_true")
a = ap.parse_args()
dev = a.device
ROPE = {"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25}
stock_kernel = mq.torch_chunk_gated_delta_rule
stock_conv = mq.causal_conv1d_fn
AC = dev if dev != "mps" else "cpu"
CAP = 0.90


def orig_kernel(*args, **kw):
    # The stock kernel casts to float32 itself, but under bf16 autocast its matmuls would drop back to bf16 and the triangular solve can refuse them.
    with torch.autocast(AC, enabled=False):
        return stock_kernel(*args, **kw)


def unit_lower_solve(L, b):
    """Solve (I + strict lower part of L) x = b by block forward substitution, with matmuls only."""
    n = L.shape[-1]
    if n == 1:
        return b
    m = n // 2
    x1 = unit_lower_solve(L[..., :m, :m], b[..., :m, :])
    x2 = unit_lower_solve(L[..., m:, m:], b[..., m:, :] - L[..., m:, :m] @ x1)
    return torch.cat([x1, x2], -2)


def lean_kernel(query, key, value, g, beta, chunk_size=64, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False, solver="blocks", **kw):
    """The stock gated delta rule with the same result, minus two costs under autograd. The stock loop writes each chunk into one big tensor
    in place, and backward then copies that whole tensor once per chunk. And it can use matmuls instead of torch.linalg.solve_triangular."""
    with torch.autocast(AC, enabled=False):
        dtype0 = query.dtype
        B, T, _, Dk = key.shape
        Hv, Dv = value.shape[-2:]
        q, k, v, b, d = [x.transpose(1, 2).to(torch.float32) for x in (query, key, value, beta, g)]
        if use_qk_l2norm_in_kernel:
            q, k = mq.l2norm(q, dim=-1, eps=1e-6), mq.l2norm(k, dim=-1, eps=1e-6)
        q = q * Dk ** -0.5
        pad = (chunk_size - T % chunk_size) % chunk_size
        q, k, v = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v))
        b, d = (F.pad(x, (0, pad)) for x in (b, d))
        kb, vb = k * b.unsqueeze(-1), v * b.unsqueeze(-1)
        q, k, kb, vb = [x.reshape(B, Hv, -1, chunk_size, x.shape[-1]) for x in (q, k, kb, vb)]
        d = d.reshape(B, Hv, -1, chunk_size)
        up = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device).triu(1)
        cum = d.cumsum(3)
        pair = (cum.unsqueeze(4) - cum.unsqueeze(3)).masked_fill(up, float("-inf")).exp()
        kt = k.transpose(-1, -2)
        L = (kb @ kt) * pair
        intra = (q @ kt) * pair
        cexp = cum.exp().unsqueeze(-1)
        rhs = torch.cat([vb, kb * cexp], -1)
        if solver == "trsm":
            x = torch.linalg.solve_triangular(L, rhs, upper=False, unitriangular=True)
        else:
            x = unit_lower_solve(L, rhs)
        new, kc = x[..., :Dv], x[..., Dv:]
        S = torch.zeros(B, Hv, Dk, Dv, dtype=new.dtype, device=new.device) if initial_state is None else initial_state.to(new)
        qd = q * cexp
        kd = (k * (cum[..., -1:] - cum).exp().unsqueeze(-1)).transpose(-1, -2)
        cd = cum[..., -1].exp()[..., None, None]
        outs = []
        for new_i, kc_i, qd_i, intra_i, kd_i, cd_i in zip(new.unbind(2), kc.unbind(2), qd.unbind(2), intra.unbind(2), kd.unbind(2), cd.unbind(2)):
            vn = new_i - kc_i @ S
            outs.append(qd_i @ S + intra_i @ vn)
            S = S * cd_i + kd_i @ vn
        out = torch.stack(outs, 2).reshape(B, Hv, -1, Dv)[:, :, :T].transpose(1, 2).to(dtype0)
        return out, (S if output_final_state else None)


def shift_conv(hidden_states, weight, bias=None, activation=None, **kw):
    """The same causal depthwise filter as F.conv1d with groups=channels, written as a weighted sum of shifted copies."""
    T = hidden_states.shape[-1]
    K = weight.shape[-1]
    x = hidden_states.to(weight.dtype)
    out = x * weight[:, K - 1:K]
    for j in range(1, K):
        if j < T:
            out = out + F.pad(x[:, :, :-j], (j, 0)) * weight[:, K - 1 - j:K - j]
    if bias is not None:
        out = out + bias[:, None]
    if activation is not None:
        out = mq.ACT2FN[activation](out)
    return out.to(hidden_states.dtype)


def kernel_check():
    """Same answer and same gradient as the stock kernel, on this device, in float32."""
    torch.manual_seed(0)
    B_, T_, H_, Dk_, Dv_ = 2, 150, 4, 32, 24
    base = [torch.randn(B_, T_, H_, Dk_, device=dev), torch.randn(B_, T_, H_, Dk_, device=dev), torch.randn(B_, T_, H_, Dv_, device=dev)]
    g_, b_ = -torch.rand(B_, T_, H_, device=dev) * 0.5, torch.rand(B_, T_, H_, device=dev)

    def run(fn, **kw):
        q_, k_, v_ = [x.clone().requires_grad_(True) for x in base]
        o, s = fn(q_, k_, v_, g=g_, beta=b_, use_qk_l2norm_in_kernel=True, output_final_state=True, **kw)
        (o.pow(2).sum() + s.pow(2).sum()).backward()
        return o.detach(), s.detach(), k_.grad
    o0, s0, g0 = run(orig_kernel)
    for name, kw in (("in place removed, triangular solve", dict(solver="trsm")), ("in place removed, matmul solve", dict(solver="blocks"))):
        o1, s1, g1 = run(lean_kernel, **kw)
        print(f"kernel check, {name}: max diff of output {float((o1 - o0).abs().max()):.2e}, state {float((s1 - s0).abs().max()):.2e}, gradient {float((g1 - g0).abs().max()):.2e} (output rms {float(o0.pow(2).mean().sqrt()):.3f}, gradient rms {float(g0.pow(2).mean().sqrt()):.3f})", flush=True)
    x_ = torch.randn(B_, 12, T_, device=dev)
    w_ = torch.randn(12, 4, device=dev)
    print(f"conv check, shift conv against F.conv1d: max diff {float((shift_conv(x_, w_, activation='silu') - stock_conv(x_, w_, activation='silu')).abs().max()):.2e}", flush=True)


def cfg(h=1024, L=4, types=None, ffn=3584, H=8, kv=2, D=256, kh=16, kd=128, vh=16, vd=128, V=1000, conv=4):
    if types is None:
        types = ["linear_attention" if (i + 1) % 4 else "full_attention" for i in range(L)]
    c = Qwen3_5TextConfig(vocab_size=V, hidden_size=h, intermediate_size=ffn, num_hidden_layers=L, num_attention_heads=H, num_key_value_heads=kv, head_dim=D,
                          linear_num_key_heads=kh, linear_key_head_dim=kd, linear_num_value_heads=vh, linear_value_head_dim=vd, linear_conv_kernel_dim=conv,
                          layer_types=types, rope_parameters=ROPE, tie_word_embeddings=True, hidden_act="silu", rms_norm_eps=1e-6, max_position_embeddings=262144)
    c._attn_implementation = "sdpa"
    return c


def sync():
    if dev == "cuda":
        torch.cuda.synchronize()
    elif dev == "mps":
        torch.mps.synchronize()


def peak():
    return torch.cuda.max_memory_allocated() / 2**30 if dev == "cuda" else float("nan")


def once(label, c, B, T, steps, warm, amp, per_layer, train):
    if dev == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    model = opt = None
    try:
        model = mq.Qwen3_5ForCausalLM(c).to(dev)
        n = sum(p.numel() for p in model.parameters())
        emb = model.model.embed_tokens.weight.numel()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-5, fused=(dev == "cuda")) if train else None
        ids = torch.randint(0, c.vocab_size, (B, T + 1), device=dev)
        t0 = None
        for i in range(steps):
            if i == warm:
                sync()
                t0 = time.perf_counter()
            with torch.autocast(AC, dtype=torch.bfloat16, enabled=amp and dev == "cuda"), torch.set_grad_enabled(train):
                logits = model(input_ids=ids[:, :-1], use_cache=False).logits
                if train:
                    loss = F.cross_entropy(logits.reshape(-1, c.vocab_size), ids[:, 1:].reshape(-1))
            if train:
                loss.backward()
                opt.step()
                opt.zero_grad(set_to_none=True)
        sync()
        dt = time.perf_counter() - t0
        rate = B * T * (steps - warm) / dt
        extra = f" {1e6 / rate / per_layer:8.1f} us/token/layer" if per_layer else ""
        print(f"{label:62s} body {(n - emb) / 1e6:6.1f}M B={B:<3d} T={T:<5d} {rate:9.0f} tokens/s  peak {peak():5.2f} GiB{extra}", flush=True)
        return "ok"
    except torch.cuda.OutOfMemoryError:
        return "oom"
    except RuntimeError as e:
        print(f"{label:62s} B={B} T={T} failed: {str(e)[:120]}", flush=True)
        return "failed"
    finally:
        del model, opt


def timed(label, c, B, T, steps=11, warm=3, amp=True, per_layer=None, kernel=None, train=True, conv=None):
    mq.torch_chunk_gated_delta_rule = kernel or orig_kernel
    mq.causal_conv1d_fn = conv or stock_conv
    if a.quick:
        steps, warm = 3, 1
    while B >= 1:
        result = once(label, c, B, T, steps, warm, amp, per_layer, train)
        gc.collect()
        if dev == "cuda":
            torch.cuda.empty_cache()
        if result != "oom":
            break
        print(f"{label:62s} B={B} T={T} does not fit under the cap, halving", flush=True)
        B //= 2


print(f"device {dev}, torch {torch.__version__}, cuda build {torch.version.cuda}")
if dev == "cuda":
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    torch.cuda.set_per_process_memory_fraction(CAP)
    print(f"gpu {torch.cuda.get_device_name(0)}, {total:.1f} GiB, capped at {total * CAP:.1f} GiB so nothing pages to system RAM")
print("flash-linear-attention installed:", importlib.util.find_spec("fla") is not None, ", causal-conv1d installed:", importlib.util.find_spec("causal_conv1d") is not None, flush=True)
kernel_check()
Q = a.quick
h, ffn, N = (128, 256, 2048) if Q else (1024, 3584, 8192)
sz = dict(h=h, ffn=ffn, D=32 if Q else 256, kd=16 if Q else 128, vd=16 if Q else 128)
LT, FT = ["linear_attention"] * 4, ["full_attention"] * 4
Ts = (64, 128) if Q else (512, 1024, 2048)
T0 = 128 if Q else 1024
lean = functools.partial(lean_kernel, solver="blocks")
FAST = dict(kernel=lean, conv=shift_conv)
print("\n--- one kind of block only, 4 layers, tiny vocab: cost of the mixer plus the MLP ---")
for T in Ts:
    timed("linear attention (stock kernel, stock conv)", cfg(types=LT, **sz), N // T, T, per_layer=4)
for T in Ts:
    timed("linear attention (lean kernel, shift conv)", cfg(types=LT, **sz), N // T, T, per_layer=4, **FAST)
for T in Ts:
    timed("full attention (stock 8 heads, D=256)", cfg(types=FT, **sz), N // T, T, per_layer=4)
timed("full attention, Qwen3 shape (16 heads, D=64, kv=4)", cfg(types=FT, H=16, kv=4, **{**sz, "D": 16 if Q else 64}), N // T0, T0, per_layer=4)
print("\n--- what makes linear attention slow: same model, same T ---")
timed("stock kernel, shift conv", cfg(types=LT, **sz), N // T0, T0, per_layer=4, conv=shift_conv)
timed("lean kernel, stock conv", cfg(types=LT, **sz), N // T0, T0, per_layer=4, kernel=lean)
timed("in-place writes removed, triangular solve kept, shift conv", cfg(types=LT, **sz), N // T0, T0, per_layer=4, kernel=functools.partial(lean_kernel, solver="trsm"), conv=shift_conv)
timed("no conv at all (kernel 1), lean kernel", cfg(types=LT, conv=1, **sz), N // T0, T0, per_layer=4, kernel=lean, conv=shift_conv)
timed("forward only, stock kernel, stock conv", cfg(types=LT, **sz), N // T0, T0, per_layer=4, train=False)
timed("forward only, lean kernel, shift conv", cfg(types=LT, **sz), N // T0, T0, per_layer=4, train=False, **FAST)
for cs in (16, 32, 128):
    timed(f"lean kernel, shift conv, chunk {cs} (default 64)", cfg(types=LT, **sz), N // T0, T0, per_layer=4, kernel=functools.partial(lean_kernel, chunk_size=cs, solver="blocks"), conv=shift_conv)
print("\n--- memory shape, lean kernel, shift conv ---")
kd0, vd0 = sz["kd"], sz["vd"]
timed("key dims 1/2", cfg(types=LT, **{**sz, "kd": kd0 // 2}), N // T0, T0, per_layer=4, **FAST)
timed("key dims 1/4", cfg(types=LT, **{**sz, "kd": kd0 // 4}), N // T0, T0, per_layer=4, **FAST)
timed("value dims 1/2", cfg(types=LT, **{**sz, "vd": vd0 // 2}), N // T0, T0, per_layer=4, **FAST)
timed("8 key heads x 16 value heads", cfg(types=LT, kh=8, **sz), N // T0, T0, per_layer=4, **FAST)
timed("no bf16 autocast", cfg(types=LT, **sz), N // T0, T0, amp=False, per_layer=4, **FAST)
if dev == "cuda":
    torch.set_float32_matmul_precision("high")
    timed("TF32 matmul in the fp32 kernel", cfg(types=LT, **sz), N // T0, T0, per_layer=4, **FAST)
    torch.set_float32_matmul_precision("highest")
print("\n--- softmax width: one full-attention layer, same stream ---")
for V in (248320, 101760, 20000):
    v = V // 8 if Q else V
    timed(f"1 full-attention layer, vocab {v}", cfg(types=FT[:1], L=1, V=v, **sz), 4, T0)
print("\n--- whole models, one optimizer step per line includes Adam ---")
big = dict(h=h, ffn=ffn, D=sz["D"], kd=kd0, vd=vd0)
if not Q:
    small = dict(h=512, L=12, ffn=1792, H=4, D=256, kd=64, vd=64)
    timed("0.8B shape 1024x24, 3:1, vocab 248320, stock kernel", cfg(L=24, V=248320, **big), 2, 1024)
    timed("0.8B shape 1024x24, 3:1, vocab 248320, lean kernel, shift conv", cfg(L=24, V=248320, **big), 2, 1024, **FAST)
    timed("0.8B shape 1024x24, 3:1, vocab 20000, stock kernel", cfg(L=24, V=20000, **big), 4, 1024)
    timed("0.8B shape 1024x24, 3:1, vocab 20000, lean kernel, shift conv", cfg(L=24, V=20000, **big), 4, 1024, **FAST)
    timed("0.8B shape 1024x24, all full attention, vocab 20000", cfg(L=24, V=20000, types=["full_attention"] * 24, **big), 4, 1024)
    timed("768x16, 3:1, ffn 2688, vocab 20000, lean kernel, shift conv", cfg(h=768, L=16, ffn=2688, D=192, kd=96, vd=96, V=20000), 8, 1024, **FAST)
    timed("512x12, 3:1, ffn 1792, 4 heads, vocab 20000, stock kernel", cfg(V=20000, **small), 16, 1024)
    timed("512x12, 3:1, ffn 1792, 4 heads, vocab 20000, lean kernel, shift conv", cfg(V=20000, **small), 16, 1024, **FAST)
    timed("512x12, all full attention, ffn 1792, 4 heads, vocab 20000", cfg(V=20000, types=["full_attention"] * 12, **small), 16, 1024)
    timed("512x12, 3:1, ffn 1792, 4 heads, vocab 248320, lean kernel, shift conv", cfg(V=248320, **small), 16, 1024, **FAST)
else:
    timed("small model", cfg(L=4, V=500, **big), 2, 128, **FAST)
print("done", flush=True)
