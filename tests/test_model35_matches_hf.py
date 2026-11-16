"""The from-scratch hybrid reproduces transformers' Qwen3.5, and its bf16 kernel stays close to fp32.

    python -m tests.test_model35_matches_hf            (or pytest), about half a minute on CPU
    python -m tests.test_model35_matches_hf --slow     also the bf16 gradient on 6 real layers, a few minutes on CPU

The real-weights tests need Qwen/Qwen3.5-0.8B in the HF cache and skip with a message if it is missing.
"""
import copy
import os
import sys
import tempfile

import torch
import torch.nn.functional as F
import transformers.models.qwen3_5.modeling_qwen3_5 as mq
from transformers import AutoModelForCausalLM
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

from mathlm import model35
from mathlm.model35 import CausalLM35, Model35Config, gated_delta_rule, unit_lower_solve

REPO = "Qwen/Qwen3.5-0.8B"


def tiny(**kw) -> Model35Config:
    base = dict(vocab_size=500, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
                num_key_value_heads=2, head_dim=32, linear_num_key_heads=4, linear_num_value_heads=8,
                linear_key_head_dim=8, linear_value_head_dim=16, max_position_embeddings=512, precision="fp32")
    return Model35Config(**{**base, **kw})


def stock(cfg: Model35Config):
    hf = AutoModelForCausalLM.from_config(Qwen3_5TextConfig.from_dict(cfg.to_hf_config()), attn_implementation="eager")
    return hf.float()


def cosine(a: dict, b: dict) -> float:
    """Over many values a float32 sum loses accuracy and a cosine can exceed 1, so everything is summed in float64."""
    dot = sum(float((a[k].double() * b[k].double()).sum()) for k in a)
    na = sum(float(a[k].double().pow(2).sum()) for k in a)
    nb = sum(float(b[k].double().pow(2).sum()) for k in a)
    return dot / (na * nb) ** 0.5


def grads(model, loss_fn) -> dict:
    model.zero_grad(set_to_none=True)
    loss_fn(model).backward()
    return {k: p.grad.detach().clone() for k, p in model.named_parameters() if p.grad is not None}


def ours_loss(x):
    def fn(model):
        return F.cross_entropy(model.forward_logits(x[:, :-1]).reshape(-1, model.config.vocab_size).float(), x[:, 1:].reshape(-1))
    return fn


def hf_loss(x, vocab):
    def fn(model):
        return F.cross_entropy(model(input_ids=x[:, :-1], use_cache=False).logits.reshape(-1, vocab).float(), x[:, 1:].reshape(-1))
    return fn


def test_unit_lower_solve_matches_triangular_solve():
    torch.manual_seed(0)
    L, b = torch.randn(3, 64, 64).double() * 0.1, torch.randn(3, 64, 5).double()
    x0 = torch.linalg.solve_triangular(L, b, upper=False, unitriangular=True)
    diff = (unit_lower_solve(L, b) - x0).abs().max().item()
    print(f"unit_lower_solve against solve_triangular, float64: {diff:.1e}")
    assert diff < 1e-10


def test_kernel_matches_hf():
    """Different key and value dims, a length that is not a multiple of the chunk size."""
    torch.manual_seed(0)
    B, T, H, Dk, Dv = 2, 150, 4, 8, 24
    base = [torch.randn(B, T, H, Dk), torch.randn(B, T, H, Dk), torch.randn(B, T, H, Dv)]
    g, beta = -torch.rand(B, T, H) * 0.5, torch.rand(B, T, H)

    def run(fn):
        q, k, v = [x.clone().requires_grad_(True) for x in base]
        out = fn(q, k, v)
        out.pow(2).sum().backward()
        return out.detach(), k.grad
    o0, g0 = run(lambda q, k, v: mq.torch_chunk_gated_delta_rule(q, k, v, g=g, beta=beta, use_qk_l2norm_in_kernel=True)[0])
    o1, g1 = run(lambda q, k, v: gated_delta_rule(q, k, v, g, beta))
    print(f"kernel against transformers, fp32: output {(o1 - o0).abs().max():.1e}, gradient {(g1 - g0).abs().max():.1e}")
    assert (o1 - o0).abs().max() < 1e-5 and (g1 - g0).abs().max() < 1e-4


def test_tiny_model_matches_hf():
    torch.manual_seed(0)
    cfg = tiny()
    ours = CausalLM35(cfg)
    hf = stock(cfg)
    hf.load_state_dict(ours.state_dict(), strict=True)
    x = torch.randint(0, cfg.vocab_size, (2, 151))
    with torch.no_grad():
        a, b = ours.forward_logits(x), hf(input_ids=x, use_cache=False).logits
    diff = (a - b).abs().max().item()
    ga, gb = grads(ours, ours_loss(x)), grads(hf, hf_loss(x, cfg.vocab_size))
    gmax = max((ga[k] - gb[k]).abs().max().item() for k in ga)
    cos = cosine(ga, gb)
    print(f"tiny model against transformers, fp32: logits {diff:.1e}, gradient max diff {gmax:.1e}, cosine {cos:.7f}")
    assert diff < 1e-4 and cos > 0.99999


def test_main_config_counts_match_hf():
    cfg = Model35Config()
    with torch.device("meta"):
        ours, hf = CausalLM35(cfg), AutoModelForCausalLM.from_config(Qwen3_5TextConfig.from_dict(cfg.to_hf_config()))
    a, b = ours.state_dict(), hf.state_dict()
    assert set(a) == set(b), set(a) ^ set(b)
    assert all(a[k].shape == b[k].shape for k in a)
    print(f"main config: same keys and shapes as the stock class, body {ours.num_params(True) / 1e6:.1f}M, total {ours.num_params() / 1e6:.1f}M")


def test_export_round_trip():
    torch.manual_seed(1)
    ours = CausalLM35(tiny()).eval()
    x = torch.randint(0, 500, (1, 100))
    with tempfile.TemporaryDirectory() as d:
        ours.save_hf(d)
        hf = AutoModelForCausalLM.from_pretrained(d, dtype=torch.float32).eval()
        rounded = copy.deepcopy(ours)                  # save_hf stores bf16, so compare with the same rounding
        for p in rounded.parameters():
            p.data = p.data.to(torch.bfloat16).float()
        with torch.no_grad():
            diff = (rounded.forward_logits(x) - hf(input_ids=x, use_cache=False).logits).abs().max().item()
        print(f"export round trip, class {type(hf).__name__}: logits {diff:.1e}, files {sorted(os.listdir(d))}")
        assert diff < 1e-3 and type(hf).__name__ == "Qwen3_5ForCausalLM"


def _kernel_dtypes(model, x) -> set:
    seen, real = set(), model35.gated_delta_rule

    def spy(q, *a, **k):
        seen.add(q.dtype)
        return real(q, *a, **k)
    model35.gated_delta_rule = spy
    try:
        with torch.no_grad():
            model.forward_logits(x)
    finally:
        model35.gated_delta_rule = real
    return seen


def test_kernel_runs_in_the_promised_dtype():
    torch.manual_seed(3)
    bf, fp = CausalLM35(tiny(precision="bf16")), CausalLM35(tiny(precision="fp32"))
    x = torch.randint(0, 500, (1, 80))
    assert _kernel_dtypes(bf, x) == {torch.float32}, "no autocast: plain fp32"
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert _kernel_dtypes(bf, x) == {torch.bfloat16}, "bf16 autocast: the kernel must follow"
        assert _kernel_dtypes(fp, x) == {torch.float32}, "precision=fp32 must ignore autocast"
        with torch.no_grad():
            assert bf.model(x).dtype == torch.bfloat16
    assert all(p.dtype == torch.float32 for p in bf.parameters()), "weights must stay fp32"


def test_bf16_compute_close_to_fp32():
    """The training setup: fp32 weights under bf16 autocast. precision=bf16 against fp32, same weights."""
    torch.manual_seed(2)
    a = CausalLM35(tiny(precision="fp32"))
    b = CausalLM35(tiny(precision="bf16"))
    b.load_state_dict(a.state_dict())
    x = torch.randint(0, 500, (2, 201))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        with torch.no_grad():
            la, lb = a.forward_logits(x).float(), b.forward_logits(x).float()
        ga, gb = grads(a, ours_loss(x)), grads(b, ours_loss(x))
    cos = cosine(ga, gb)
    print(f"bf16 against fp32 kernel and norms, tiny model under autocast: logits {(la - lb).abs().max():.1e}, gradient cosine {cos:.5f}")
    assert cos > 0.99


def _real_rows():
    import gzip
    import json

    with gzip.open("experiments/arch35/testdata.json.gz", "rt", encoding="utf-8") as f:
        return [torch.tensor(x[:150])[None] for x, _ in json.load(f)["math"][:2]]


def _cached() -> bool:
    try:
        AutoModelForCausalLM.from_pretrained(REPO, dtype=torch.bfloat16, local_files_only=True)
        return True
    except OSError:
        print(f"skipped: {REPO} is not in the HF cache")
        return False


def test_real_weights_match_hf():
    if not _cached():
        return
    hf = AutoModelForCausalLM.from_pretrained(REPO, dtype=torch.float32, local_files_only=True, attn_implementation="eager").eval()
    ours = CausalLM35(Model35Config.from_hf_config(hf.config, "fp32")).eval()
    ours.load_state_dict(hf.state_dict(), strict=True)
    worst = 0.0
    with torch.no_grad():
        for x in _real_rows():
            a, b = ours.forward_logits(x), hf(input_ids=x, use_cache=False).logits
            worst = max(worst, (a - b).abs().max().item())
            assert (a.argmax(-1) == b.argmax(-1)).all()
    print(f"real Qwen3.5-0.8B against transformers, fp32: max logit diff {worst:.1e}, same top-1 everywhere")
    assert worst < 2e-3


def slow_bf16_gradient_on_real_layers(n_layers: int = 6):
    if not _cached():
        return
    hf = AutoModelForCausalLM.from_pretrained(REPO, dtype=torch.float32, local_files_only=True, attn_implementation="eager")
    sd = hf.state_dict()
    keep = {k: v for k, v in sd.items() if "layers." not in k or int(k.split("layers.")[1].split(".")[0]) < n_layers}
    def make(precision):
        cfg = Model35Config.from_hf_config(hf.config, precision)
        cfg.num_hidden_layers, cfg.layer_types = n_layers, cfg.layer_types[:n_layers]
        m = CausalLM35(cfg)
        m.load_state_dict(keep, strict=True)
        return m
    x = _real_rows()[0][:, :129]
    with torch.autocast("cpu", dtype=torch.bfloat16):
        g0 = grads(make("fp32"), ours_loss(x))
        g1 = grads(make("bf16"), ours_loss(x))
    name = {k: v for k, v in g0.items() if "embed_tokens" not in k and "lm_head" not in k}
    print(f"bf16 against fp32, {n_layers} real layers under autocast: gradient cosine {cosine(name, g1):.5f}, "
          f"in_proj_qkv only {cosine({k: v for k, v in name.items() if 'in_proj_qkv' in k}, g1):.5f}")


if __name__ == "__main__":
    for fn in (test_unit_lower_solve_matches_triangular_solve, test_kernel_matches_hf, test_tiny_model_matches_hf, test_main_config_counts_match_hf,
               test_export_round_trip, test_kernel_runs_in_the_promised_dtype, test_bf16_compute_close_to_fp32, test_real_weights_match_hf):
        fn()
        print(f"{fn.__name__}: ok", flush=True)
    if "--slow" in sys.argv:
        slow_bf16_gradient_on_real_layers()
    print("model35 parity: PASS")
