# Instrumented Qwen3.5-0.8B. Forward passes only. Interventions are set in AB and read by hooks.
# Works on cuda, mps and cpu. Needs no dataset: inputs come from testdata.json.gz.
import gzip
import json
import math
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import transformers.models.qwen3_5.modeling_qwen3_5 as mq
from transformers import AutoModelForCausalLM
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

HERE = Path(__file__).resolve().parent
AB, COL = {}, {"on": False}
DEV = {"d": torch.device("cpu")}
CUR = {"layer": None}
_kernel, _conv, _rope = mq.torch_chunk_gated_delta_rule, mq.causal_conv1d_fn, mq.apply_rotary_pos_emb
NOOP = ("fn_kernel", "fn_mem", "fn_z", "fn_write", "fn_read", "fn_mlp", "fn_qfull", "fn_kfull", "fn_vfull", "fn_full", "fn_conv")


def collect(**fns):
    for n in NOOP:
        COL[n] = lambda *a, **k: None
    COL.update(fns)
    COL["on"] = True


def stop():
    COL["on"] = False
    COL.pop("want_state", None)


def proj(x, P, g=1.0):
    return (x @ P) @ P.T * g


def kernel(query, key, value, g, beta, **kw):
    li = CUR["layer"]
    if COL["on"]:
        COL["fn_kernel"](li, query, key, value, g, beta)
        if COL.get("want_state"):
            kw["output_final_state"] = True
    if li in AB.get("gdn_key", ()):
        # Shrink the address space of a head. Normalise first and do not normalise again: Q mostly lies outside K's top
        # directions, so renormalising a projected query would inflate the read and charge that to the address cut.
        query, key = mq.l2norm(query), mq.l2norm(key)
        for h in range(query.shape[2]):
            P = AB["gdn_key"][li][h]
            if P is not None:
                query[:, :, h] = proj(query[:, :, h], P)
                key[:, :, h] = proj(key[:, :, h], P)
        kw["use_qk_l2norm_in_kernel"] = False
    if li in AB.get("gdn_val", ()):
        for h in range(value.shape[2]):
            P = AB["gdn_val"][li][h]
            if P is not None:
                value[:, :, h] = proj(value[:, :, h], P)
    if li in AB.get("gdn_blind", ()):
        # Take content addressing away and keep everything else. Every chosen head gets one constant key and query, so the state
        # collapses to a gated running average of V, read at about its usual size. Tests "lookup table or running average?".
        spec = AB["gdn_blind"][li]
        query, key = mq.l2norm(query), mq.l2norm(key)
        mk = spec["mask"]
        key[:, :, mk] = spec["e"][mk]
        query[:, :, mk] = spec["e"][mk] * spec["c"][mk][:, None]
        kw["use_qk_l2norm_in_kernel"] = False
    if "gdn_tie_qk" in AB:                   # read with the write key: query := key
        query = key
    if "gdn_decay" in AB:
        g = g * AB["gdn_decay"]
    if li in AB.get("head_decay", ()):       # per-head forget multiplier, e.g. make the fast heads truly memoryless
        g = g * AB["head_decay"][li][None, None, :]
    if "gdn_beta" in AB:
        beta = beta * 0 + AB["gdn_beta"]
    out, st = _kernel(query, key, value, g=g, beta=beta, **kw)
    if COL["on"]:
        COL["fn_mem"](li, out, st)
    if li in AB.get("head_off", ()):         # silence some heads: a zero read stays zero through the norm
        out = out.clone()
        out[:, :, AB["head_off"][li]] = 0
    return out, st


def conv(hidden_states, weight, bias=None, activation=None, **kw):
    if "conv_now" in AB:                     # same filter size, but all of it on the current token: no delay line
        w = weight.clone()
        s = torch.sign(w.sum(-1, keepdim=True))
        n = w.norm(dim=-1, keepdim=True)
        w = w * 0
        w[..., -1:] = s * n
        weight = w
    return _conv(hidden_states, weight, bias, activation=activation, **kw)


def rope(q, k, cos, sin, unsqueeze_dim=1):
    if "rope_off" in AB:
        return q, k
    return _rope(q, k, cos, sin, unsqueeze_dim)


def eager(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
    key_states = mq.repeat_kv(key, module.num_key_value_groups)
    value_states = mq.repeat_kv(value, module.num_key_value_groups)
    s = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    T = s.shape[-1]
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=s.device), 1)
    if "reach" in AB:                        # the first token stays visible: only the reach is being tested
        idx = torch.arange(T, device=s.device)
        far = (idx[:, None] - idx[None, :]) > AB["reach"]
        far[:, 0] = False
        mask = mask | far
    if COL["on"] and "fn_score" in COL:
        COL["fn_score"](module.layer_idx, s, mask)
    w = s.masked_fill(mask, float("-inf")).softmax(-1)
    if COL["on"]:
        COL["fn_full"](module.layer_idx, w)
    return torch.matmul(w, value_states).transpose(1, 2).contiguous(), w


mq.torch_chunk_gated_delta_rule = kernel
mq.causal_conv1d_fn = conv
mq.apply_rotary_pos_emb = rope
mq.eager_attention_forward = eager
ALL_ATTENTION_FUNCTIONS["eager"] = eager


def load(device, model_id="Qwen/Qwen3.5-0.8B"):
    DEV["d"] = torch.device(device)
    m = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32, attn_implementation="eager").to(device).eval()
    H_, D_ = m.config.num_attention_heads, m.config.head_dim
    Hl = m.config.linear_num_value_heads
    for i, layer in enumerate(m.model.layers):
        if layer.block_type == "linear_attention":
            la = layer.linear_attn
            la.register_forward_pre_hook(lambda mod, a, kw, i=i: CUR.__setitem__("layer", i), with_kwargs=True)

            def gated(self, hs, gate, i=i, orig=la.norm.forward):
                if COL["on"]:
                    COL["fn_z"](i, gate)
                if "z_head" in AB:           # one gate per head instead of one per dimension
                    g2 = gate.reshape(-1, Hl, gate.shape[-1])
                    gate = g2.mean(-1, keepdim=True).expand_as(g2).reshape(gate.shape)
                if i in AB.get("z_off", ()):  # constant gate at its average opening
                    gate = gate * 0 + AB["z_off"][i]
                return orig(hs, gate)

            la.norm.forward = types.MethodType(lambda self, hs, gate, f=gated: f(self, hs, gate), la.norm)
            la.register_forward_hook(lambda mod, a, out, i=i: (out * 0 if i in AB.get("skip_linear", ()) else out))
            la.register_forward_hook(lambda mod, a, out, i=i: (COL["fn_write"](i, "mixer", out) if COL["on"] else None, out)[1])
        else:
            sa = layer.self_attn

            def qhook(mod, a, out, i=i):
                B, T, _ = out.shape
                x = out.view(B, T, H_, 2 * D_)
                qq, gg = x[..., :D_], x[..., D_:]
                if COL["on"]:
                    COL["fn_qfull"](i, qq, gg)
                if "gate_head" in AB:
                    gg = gg.mean(-1, keepdim=True).expand_as(gg)
                if i in AB.get("gate_off", ()):
                    gg = gg * 0 + AB["gate_off"][i]
                return torch.cat([qq, gg], -1).view(B, T, -1)

            sa.q_proj.register_forward_hook(qhook)

            # Address cuts act after q_norm and k_norm. Before them, the norm would rescale a shrunken query and charge that to the cut.
            def qnorm_hook(mod, a, out, i=i):
                if COL["on"]:
                    COL["fn_kfull"](i, out, True)
                if i in AB.get("full_key", ()):
                    out = out.clone()
                    group = H_ // m.config.num_key_value_heads
                    for h in range(H_):
                        out[:, :, h] = proj(out[:, :, h], AB["full_key"][i][h // group])
                return out

            sa.q_norm.register_forward_hook(qnorm_hook)

            def knorm_hook(mod, a, out, i=i):
                if COL["on"]:
                    COL["fn_kfull"](i, out, False)
                if i in AB.get("full_key", ()):
                    out = out.clone()
                    for g_ in range(out.shape[2]):
                        out[:, :, g_] = proj(out[:, :, g_], AB["full_key"][i][g_])
                return out

            sa.k_norm.register_forward_hook(knorm_hook)

            def vhook(mod, a, out, i=i):
                if COL["on"]:
                    COL["fn_vfull"](i, out)
                if i in AB.get("full_val", ()):
                    return proj(out, AB["full_val"][i])
                return out

            sa.v_proj.register_forward_hook(vhook)

            def shook(mod, a, out, i=i):
                if COL["on"]:
                    COL["fn_write"](i, "mixer", out[0])
                if i in AB.get("skip_full", ()):
                    return (out[0] * 0,) + tuple(out[1:])
                return out

            sa.register_forward_hook(shook)

        def mlp_forward(self, x, i=i):
            g, u = self.act_fn(self.gate_proj(x)), self.up_proj(x)
            p = g * u
            if COL["on"]:
                COL["fn_mlp"](i, g, u)
            if i in AB.get("rules", ()):
                p = p * AB["rules"][i]
            out = self.down_proj(p)
            if COL["on"]:
                COL["fn_write"](i, "mlp", out)
            if i in AB.get("skip_mlp", ()):
                return out * 0
            return out

        layer.mlp.forward = types.MethodType(mlp_forward, layer.mlp)

        def rd(mod, a, out, i=i, which=0):
            if COL["on"]:
                COL["fn_read"](i, which, a[0], out)
            if i in AB.get("bus", ()):
                P, g = AB["bus"][i][which]
                return proj(out, P, g)
            return out

        layer.input_layernorm.register_forward_hook(lambda m_, a, o, f=rd: f(m_, a, o, which=0))
        layer.post_attention_layernorm.register_forward_hook(lambda m_, a, o, f=rd: f(m_, a, o, which=1))
    return m


@torch.inference_mode()
def hidden(m, ids):
    x = torch.as_tensor(ids, dtype=torch.long, device=DEV["d"])[None]
    return m.model(input_ids=x, use_cache=False).last_hidden_state[0]


def float_dev():
    """Accumulate covariances in float64 where the device allows it. MPS has no float64."""
    return torch.float32 if DEV["d"].type == "mps" else torch.float64


def eig(cov):
    """eigh is not on MPS: run it on the CPU there, and return vectors on the working device as float32."""
    if DEV["d"].type == "mps":
        vals, vecs = torch.linalg.eigh(cov.cpu().double())
    else:
        vals, vecs = torch.linalg.eigh(cov)
    return vals, vecs.float().to(DEV["d"])


def load_testdata(quick=False):
    with gzip.open(HERE / "testdata.json.gz", "rt", encoding="utf-8") as f:
        td = json.load(f)
    for k in ("math", "finemath", "fineweb", "finemath_long", "fineweb_long"):
        td[k] = [(np.array(x, dtype=np.int64), int(s)) for x, s in td[k]]
    td["cls"] = np.array(td["cls"], dtype=np.int64)
    if quick:
        for k in ("math", "finemath", "fineweb"):
            td[k] = [(x[:96], min(s, 48)) for x, s in td[k][:8]]
        for k in ("finemath_long", "fineweb_long"):
            td[k] = [(x[:128], s) for x, s in td[k][:1]]
        td["tasks"] = {k: [t for t in v[:2] if len(t[0]) < 300] for k, v in td["tasks"].items()}
        td["tasks"] = {k: v for k, v in td["tasks"].items() if v}
        td["carry"] = td["carry"][:60]
    return td
