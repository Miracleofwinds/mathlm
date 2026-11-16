"""Let vLLM's GDN prefill run the students' linear attention, whose keys are smaller than their values (64 and 128; Qwen3.5's
are both 128). Run it on the VM once vLLM is installed and before anything imports vLLM. It is a step of the student job of
scripts/colab_gen_start.py:

    python scripts/patch_vllm_gdn.py --model /content/students/midtrain2_545m/hf

The bug: vLLM's fused_post_conv_prep kernel (vllm/third_party/flash_linear_attention/ops/fused_gdn_prefill_post_conv.py, the
same in 0.33.0 and on main as of 2026-11-11) handles a Q/K head in one branch of an `if` and a V head in the other, and calls
the mask `mask_2d` in both: [BLOCK_T, BK] in one, [BLOCK_T, BV] in the other. Triton joins a name assigned in both branches,
so with BK != BV the kernel does not compile ("Mismatched type for mask_2d between then block ... and else block"). The
engine then dies in its first profile run, as the student job did twice on 2026-11-11. Renaming the V branch's mask is the
whole fix, and it changes nothing when K == V.

Whether or not the file needed the patch, the kernel then runs at the model's sizes on the GPU against a PyTorch reference.
A newer vLLM whose kernel has changed is checked rather than trusted. The rest of vLLM's GDN path already treats K and V
apart: the chunked prefill only asks K <= 256, and the packed decode reads K and V with masks of their own. The student
job's check of vLLM against transformers covers it end to end.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re

KERNEL = ("third_party", "flash_linear_attention", "ops", "fused_gdn_prefill_post_conv.py")
V_MASK = "mask_2d = mask_t[:, None] & mask_v[None, :]"      # the V branch's mask: from here to the kernel's end
KERNEL_END = "\ndef fused_post_conv_prep("
PATCHED = "mask_vd = mask_t[:, None] & mask_v[None, :]"


def patch_source(src: str) -> tuple[str, int]:
    """(src with the V branch's mask renamed mask_vd, the number of names renamed: 0 when the pattern is not there)."""
    start, end = src.find(V_MASK), src.find(KERNEL_END)
    if start < 0 or end < start:
        return src, 0
    body, n = re.subn(r"\bmask_2d\b", "mask_vd", src[start:end])
    return src[:start] + body + src[end:], n


def gdn_sizes(model: str | None) -> tuple[int, int, int, int]:
    """(key heads, key size, value heads, value size) of the model's linear attention; the main student's without one."""
    if not model:
        return 16, 64, 16, 128
    with open(os.path.join(model, "config.json")) as f:
        cfg = json.load(f)
    cfg = cfg.get("text_config", cfg)
    return (cfg["linear_num_key_heads"], cfg["linear_key_head_dim"], cfg["linear_num_value_heads"],
            cfg["linear_value_head_dim"])


def check_kernel(H: int, K: int, HV: int, V: int, L: int = 100, device: str = "cuda", prep=None) -> None:
    """Run fused_post_conv_prep on L random tokens (not a multiple of its 16-token blocks) and compare it with PyTorch.
    `prep` stands in for the kernel in tests on a CPU."""
    import torch
    import torch.nn.functional as F

    if prep is None:
        from vllm.third_party.flash_linear_attention.ops.fused_gdn_prefill_post_conv import fused_post_conv_prep as prep
    gen = torch.Generator(device=device).manual_seed(0)

    def rand(*shape, dtype=torch.bfloat16):
        return torch.randn(*shape, device=device, dtype=dtype, generator=gen)

    x, a, b = rand(L, 2 * H * K + HV * V), rand(L, HV), rand(L, HV)
    A_log, dt_bias = rand(HV, dtype=torch.float32), rand(HV, dtype=torch.float32)
    got = prep(conv_output=x, a=a, b=b, A_log=A_log, dt_bias=dt_bias, num_k_heads=H, head_k_dim=K, head_v_dim=V,
               apply_l2norm=True, output_g_exp=False)
    if device.startswith("cuda"):
        torch.cuda.synchronize()

    def l2(t):
        return t * torch.rsqrt((t * t).sum(-1, keepdim=True) + 1e-6)

    xf = x.float()
    want = (l2(xf[:, :H * K].view(L, H, K)), l2(xf[:, H * K:2 * H * K].view(L, H, K)), xf[:, 2 * H * K:].view(L, HV, V),
            -A_log.exp() * F.softplus(a.float() + dt_bias, threshold=20.0), torch.sigmoid(b.float()))
    # q and k are written in bf16 (2^-9 relative), v is copied, g and beta stay in fp32
    for name, g, w, tol in zip(("q", "k", "v", "g", "beta"), got, want, (1e-2, 1e-2, 0.0, 1e-4, 1e-5)):
        if g.shape != w.shape:
            raise SystemExit(f"fused_post_conv_prep at H={H} K={K} HV={HV} V={V} gives {name} as {tuple(g.shape)}, "
                             f"not {tuple(w.shape)}")
        err = ((g.float() - w).abs() / (1 + w.abs())).max().item()
        if not err <= tol:
            raise SystemExit(f"fused_post_conv_prep is wrong at H={H} K={K} HV={HV} V={V}: {name} is off by {err:.2g}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Fix vLLM's fused GDN post-conv kernel for keys smaller than values, and check it.")
    ap.add_argument("--model", help="HF directory whose linear-attention sizes the kernel is checked at "
                                    "(default: the main student's, 16 heads of 64 and 16 of 128)")
    args = ap.parse_args()
    spec = importlib.util.find_spec("vllm")                      # finds the package without importing it
    if spec is None or spec.origin is None:
        raise SystemExit("vLLM is not installed")
    path = os.path.join(os.path.dirname(spec.origin), *KERNEL)
    if not os.path.isfile(path):
        print(f"this vLLM has no {path}: nothing to patch; the check against transformers will tell", flush=True)
        return
    with open(path) as f:
        src = f.read()
    new, n = patch_source(src)
    if n:
        with open(path + ".tmp", "w") as f:
            f.write(new)
        os.replace(path + ".tmp", path)
        print(f"patched {path}: the V branch's mask renamed ({n} places)", flush=True)
    elif PATCHED in src:
        print(f"{path} is patched already", flush=True)
    else:
        print(f"{path} is not as in vLLM 0.33.0 and was left as it is", flush=True)
    H, K, HV, V = gdn_sizes(args.model)
    check_kernel(H, K, HV, V)
    print(f"fused_post_conv_prep agrees with PyTorch at {H} key heads of {K} and {HV} value heads of {V}", flush=True)


if __name__ == "__main__":
    main()
