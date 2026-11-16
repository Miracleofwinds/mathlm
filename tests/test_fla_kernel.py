"""The fla kernels give the same loss and gradients as our fp32 kernel, which tests/test_model35_matches_hf.py ties to transformers.
fla's backward is handwritten and Triton has no macOS wheels, so this needs a GPU. Run it there after changing a kernel.

    python -m tests.test_fla_kernel        about two minutes on an A100, skips without CUDA or the package

Same weights and tokens, under bf16 autocast as in training, for each shape we train. Weights are as initialised, and the initial
decays already span half-lives from under a token to thousands.
"""
import importlib.util
import sys

import torch
import torch.nn.functional as F
import yaml

from mathlm.model35 import CausalLM35, Model35Config

SHAPES = ("configs/model/hybrid545m.yaml", "configs/model/arm_key16.yaml", "configs/model/arm_stock.yaml")
GROUPS = ("in_proj_qkv", "in_proj_a", "in_proj_b", "in_proj_z", "A_log", "dt_bias", "conv1d", "norm", "out_proj", "embed_tokens")
# The lowest gradient cosine each may show. They round q, k and v on purpose, and the gradients of two batches disagree far more than 0.99.
# fla_bf16 comes first, so a crash in fla_fused does not hide its result. fla is not here: it fails on the decays, see mathlm/model35.py.
KERNELS = {"fla_bf16": 0.99, "fla_fused": 0.99}


def cosine(a: list, b: list) -> float:
    """In float64, because a float32 sum over hundreds of millions of values is not accurate enough."""
    dot = sum(float((x.double() * y.double()).sum()) for x, y in zip(a, b))
    na = sum(float(x.double().pow(2).sum()) for x in a)
    nb = sum(float(y.double().pow(2).sum()) for y in b)
    if na == 0 or nb == 0:                  # a kernel that drops a gradient must fail the check, not crash it
        return float(na == nb)
    return dot / (na * nb) ** 0.5


def compare(model_cfg: dict, kernel: str, device: str, length: int = 301) -> dict:
    """Loss and gradients of the fp32 kernel against `kernel`: the cosine for each parameter group, and the loss difference."""
    torch.manual_seed(0)
    a = CausalLM35(Model35Config.from_dict({**model_cfg, "precision": "fp32"})).to(device)
    b = CausalLM35(Model35Config.from_dict({**model_cfg, "precision": kernel})).to(device)
    b.load_state_dict(a.state_dict())
    x = torch.randint(0, model_cfg["vocab_size"], (2, length), device=device)      # 300 tokens: not a whole number of chunks

    def run(model):
        with torch.autocast(device.split(":")[0], dtype=torch.bfloat16):
            loss = F.cross_entropy(model.forward_logits(x[:, :-1]).reshape(-1, model_cfg["vocab_size"]).float(), x[:, 1:].reshape(-1))
        loss.backward()
        return loss.item(), dict(model.named_parameters())

    la, pa = run(a)
    lb, pb = run(b)
    names = list(pa)
    out = {"loss_diff": abs(la - lb), "all": cosine([pa[n].grad for n in names], [pb[n].grad for n in names]),
           "norm_ratio": float(sum(pb[n].grad.double().pow(2).sum() for n in names) / sum(pa[n].grad.double().pow(2).sum() for n in names)) ** 0.5}
    for g in GROUPS:
        chosen = [n for n in names if g in n]
        if chosen:
            out[g] = cosine([pa[n].grad for n in chosen], [pb[n].grad for n in chosen])
    return out


def check(kernel: str, floor: float) -> bool:
    worst = 1.0
    for path in SHAPES:
        with open(path) as f:
            r = compare(yaml.safe_load(f), kernel, "cuda")
        cos = {k: v for k, v in r.items() if k not in ("loss_diff", "norm_ratio")}
        print(f"{kernel}, {path}: loss diff {r['loss_diff']:.1e}, gradient norm ratio {r['norm_ratio']:.5f}, cosine " + " ".join(f"{k} {v:.5f}" for k, v in cos.items()), flush=True)
        worst = min(worst, *cos.values())
        torch.cuda.empty_cache()
    print(f"{kernel} kernel: {'PASS' if worst >= floor else 'FAIL'}, worst gradient cosine {worst:.5f}, needs {floor}", flush=True)
    return worst >= floor


def main() -> int:
    if not torch.cuda.is_available() or importlib.util.find_spec("fla") is None:
        print("skipped: needs CUDA and flash-linear-attention")
        return 0
    passed = [check(kernel, floor) for kernel, floor in KERNELS.items()]
    return 0 if all(passed) else 1


def test_fla_kernel():
    assert main() == 0


if __name__ == "__main__":
    sys.exit(main())
