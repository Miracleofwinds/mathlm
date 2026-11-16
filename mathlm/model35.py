"""Qwen3.5-compatible hybrid decoder, written from scratch: linear attention plus gated full attention.

This is the architecture of the main student. A layer's token mixer is either
    linear attention  every head keeps a memory S (key dims x value dims), written and read token by token
                      with the gated delta rule (DeltaNet), or
    full attention    ordinary causal attention whose answer is gated dimension by dimension.
By default three linear layers come before each full one.

Module names mirror HF's `Qwen3_5ForCausalLM`, so state_dict keys match and `save_hf` writes a checkpoint that the
stock class loads. tests/test_model35_matches_hf.py checks the logits and gradients against transformers, including
on the real Qwen3.5-0.8B weights. The algorithm follows transformers' `torch_chunk_gated_delta_rule` (Apache-2.0).

Precision. Weights and Adam state stay fp32, because bf16 weights round small Adam updates away. Computation follows
`precision` in the config:
    bf16  under bf16 autocast the kernel and the norms run in bf16 too. The triangular solve has no bf16 implementation,
          so the kernel solves it with matmuls (`unit_lower_solve`). Without autocast everything is plain fp32.
    fp32  the kernel and the norms always run in fp32 with autocast off, which is what transformers does.
    fla   the kernel comes from the flash-linear-attention package (Linux with CUDA), and it and the norms run in fp32. The same
          algorithm with a handwritten Triton forward and backward. Do not train on it: the gradients of the decays disagree with
          the fp32 kernel's (cosine 0.72-0.93 for A_log and dt_bias, 2026-11-06).
    fla_bf16  the same kernel on q, k, v and beta in bf16, as autocast makes them, with the norms still in fp32. Inside the kernel the
          decays and the state stay in fp32. Its gradients match (worst cosine 0.9985) and on an A100 it is 30% faster than fla
          (2026-11-06). Without autocast it is plain fla.
    fla_fused  fla_bf16 with fla's fused norms and short convolution as well. The same formulas and the same weights. What training uses:
          its gradients match (worst cosine 0.998) and on an A100, with the loss checkpoint off as well, it is 62% faster than fla_bf16
          (2026-11-06). tests/test_fla_kernel.py ties both to the fp32 kernel.
The residual stream itself stays in the embedding's dtype, fp32 in training, so small writes are not rounded away when added.
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass, fields

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import MLP, CausalLM, rope_cos_sin, rotate_half

LINEAR, FULL = "linear_attention", "full_attention"
PRECISIONS = ("bf16", "fp32", "fla", "fla_bf16", "fla_fused")


# --------------------------------------------------------------------------- config
@dataclass
class Model35Config:
    arch: str = "qwen3_5"                # build_model dispatches on this
    vocab_size: int = 101_760
    hidden_size: int = 1024
    intermediate_size: int = 3584
    num_hidden_layers: int = 24
    layer_types: list | None = None      # None = three linear layers, then one full, repeated
    # full attention
    num_attention_heads: int = 8
    num_key_value_heads: int = 2
    head_dim: int = 256
    rope_theta: float = 1e7
    partial_rotary_factor: float = 0.25  # share of each head's dimensions that RoPE rotates
    # linear attention
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 16
    linear_key_head_dim: int = 64
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    linear_chunk_size: int = 64
    # shared
    max_position_embeddings: int = 131_072   # the longest context. No parameters: it only sizes the RoPE tables, 64 MiB at this length
    rms_norm_eps: float = 1e-6
    tie_word_embeddings: bool = True
    precision: str = "bf16"

    def __post_init__(self):
        if self.layer_types is None:
            self.layer_types = [FULL if (i + 1) % 4 == 0 else LINEAR for i in range(self.num_hidden_layers)]
        assert len(self.layer_types) == self.num_hidden_layers, "need one layer type per layer"
        assert set(self.layer_types) <= {LINEAR, FULL}, f"layer types must be {LINEAR} or {FULL}"
        assert self.precision in PRECISIONS, f"precision must be one of {PRECISIONS}"
        assert self.num_attention_heads % self.num_key_value_heads == 0
        assert self.linear_num_value_heads % self.linear_num_key_heads == 0

    @classmethod
    def from_dict(cls, d: dict) -> "Model35Config":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})

    @classmethod
    def from_hf_config(cls, hf, precision: str = "fp32") -> "Model35Config":
        rope = hf.rope_parameters
        return cls(vocab_size=hf.vocab_size, hidden_size=hf.hidden_size, intermediate_size=hf.intermediate_size,
                   num_hidden_layers=hf.num_hidden_layers, layer_types=list(hf.layer_types),
                   num_attention_heads=hf.num_attention_heads, num_key_value_heads=hf.num_key_value_heads,
                   head_dim=hf.head_dim, rope_theta=rope["rope_theta"], partial_rotary_factor=rope["partial_rotary_factor"],
                   linear_num_key_heads=hf.linear_num_key_heads, linear_num_value_heads=hf.linear_num_value_heads,
                   linear_key_head_dim=hf.linear_key_head_dim, linear_value_head_dim=hf.linear_value_head_dim,
                   linear_conv_kernel_dim=hf.linear_conv_kernel_dim, max_position_embeddings=hf.max_position_embeddings,
                   rms_norm_eps=hf.rms_norm_eps, tie_word_embeddings=hf.tie_word_embeddings, precision=precision)

    def to_hf_config(self, eos_token_id: int | None = None) -> dict:
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

        hf = Qwen3_5TextConfig(
            vocab_size=self.vocab_size, hidden_size=self.hidden_size, intermediate_size=self.intermediate_size,
            num_hidden_layers=self.num_hidden_layers, layer_types=self.layer_types,
            num_attention_heads=self.num_attention_heads, num_key_value_heads=self.num_key_value_heads,
            head_dim=self.head_dim, linear_num_key_heads=self.linear_num_key_heads,
            linear_num_value_heads=self.linear_num_value_heads, linear_key_head_dim=self.linear_key_head_dim,
            linear_value_head_dim=self.linear_value_head_dim, linear_conv_kernel_dim=self.linear_conv_kernel_dim,
            max_position_embeddings=self.max_position_embeddings, rms_norm_eps=self.rms_norm_eps, tie_word_embeddings=self.tie_word_embeddings,
            rope_parameters={"rope_type": "default", "rope_theta": self.rope_theta,
                             "partial_rotary_factor": self.partial_rotary_factor},
            eos_token_id=eos_token_id)
        d = hf.to_dict()
        d.update(architectures=["Qwen3_5ForCausalLM"], dtype="bfloat16")
        return d


# --------------------------------------------------------------------------- the kernel
def unit_lower_solve(L: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Solve (I + strict lower part of L) x = b by block forward substitution, with matmuls only. Works in bf16."""
    n = L.shape[-1]
    if n == 1:
        return b
    m = n // 2
    x1 = unit_lower_solve(L[..., :m, :m], b[..., :m, :])
    x2 = unit_lower_solve(L[..., m:, m:], b[..., m:, :] - L[..., m:, :m] @ x1)
    return torch.cat([x1, x2], -2)


def compute_dtype(x: torch.Tensor) -> torch.dtype:
    """What to compute in: bf16 if the input is bf16 or bf16 autocast is on. The stream is fp32 under autocast, because the
    embedding is not an autocast op, so the input's dtype alone would never say bf16."""
    if x.dtype == torch.bfloat16:
        return x.dtype
    device_type = x.device.type
    if device_type in ("cuda", "cpu") and torch.is_autocast_enabled(device_type) and torch.get_autocast_dtype(device_type) == torch.bfloat16:
        return torch.bfloat16
    return x.dtype


def l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + eps)


def gated_delta_rule(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, g: torch.Tensor, beta: torch.Tensor,
                     chunk_size: int = 64) -> torch.Tensor:
    """Read every head's memory at every token. The recurrence, for one head:

        S_t = exp(g_t) (I - beta_t k_t k_t^T) S_{t-1} + beta_t k_t v_t^T        read_t = q_t^T S_t

    with q and k L2-normalised and q divided by sqrt(key dims). Running it token by token is slow, so each chunk is
    written at once. Inside a chunk the writes interact through a triangular system (`L`), and only the state at the
    end of the chunk is carried over to the next one.

    q, k: [B, T, H, Dk]   v: [B, T, H, Dv]   g (log decay), beta: [B, T, H]   returns [B, T, H, Dv]
    Everything runs in q's dtype. The caller decides which one, and whether autocast is off.
    """
    B, T, _, Dk = k.shape
    Hv, Dv = v.shape[-2:]
    q, k, v, beta, g = (x.transpose(1, 2) for x in (q, k, v, beta, g))      # [B, H, T, ...]
    q = l2norm(q) * Dk ** -0.5
    k = l2norm(k)
    pad = (chunk_size - T % chunk_size) % chunk_size
    q, k, v = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v))
    beta, g = (F.pad(x, (0, pad)) for x in (beta, g))
    kb, vb = k * beta.unsqueeze(-1), v * beta.unsqueeze(-1)
    q, k, kb, vb = (x.reshape(B, Hv, -1, chunk_size, x.shape[-1]) for x in (q, k, kb, vb))   # [B, H, chunks, c, D]
    g = g.reshape(B, Hv, -1, chunk_size)

    cum = g.cumsum(-1)                                                      # log decay from the chunk's start to t
    above = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device).triu(1)
    pair = (cum.unsqueeze(-1) - cum.unsqueeze(-2)).masked_fill(above, float("-inf")).exp()   # decay from write s to token t
    kt = k.transpose(-1, -2)
    L = (kb @ kt) * pair
    within = (q @ kt) * pair                                                # how much each token reads each earlier write
    to_t = cum.exp().unsqueeze(-1)
    rhs = torch.cat([vb, kb * to_t], -1)
    if q.dtype == torch.float32:
        x = torch.linalg.solve_triangular(L, rhs, upper=False, unitriangular=True)
    else:
        x = unit_lower_solve(L, rhs)
    new, kc = x[..., :Dv], x[..., Dv:]
    q_old = q * to_t                                                        # query for the state left by earlier chunks
    k_end = (k * (cum[..., -1:] - cum).exp().unsqueeze(-1)).transpose(-1, -2)   # writes, decayed to the chunk's end
    chunk_decay = cum[..., -1].exp()[..., None, None]

    S = torch.zeros(B, Hv, Dk, Dv, dtype=q.dtype, device=q.device)
    reads = []
    for i in range(q.shape[2]):
        v_new = new[:, :, i] - kc[:, :, i] @ S                              # the delta rule: only what S does not predict
        reads.append(q_old[:, :, i] @ S + within[:, :, i] @ v_new)
        S = S * chunk_decay[:, :, i] + k_end[:, :, i] @ v_new
    return torch.stack(reads, 2).reshape(B, Hv, -1, Dv)[:, :, :T].transpose(1, 2)


def _fla(module: str, name: str):
    try:
        return getattr(importlib.import_module(module), name)
    except ImportError as e:
        raise ImportError("the fla precisions need `pip install flash-linear-attention` (Linux with CUDA)") from e


def _fla_kernel():
    return _fla("fla.ops.gated_delta_rule", "chunk_gated_delta_rule")


# --------------------------------------------------------------------------- blocks
class RMSNorm35(nn.Module):
    """x / rms(x) * (1 + weight), so the learned gain starts at zero and Adam's weight decay pulls it towards one."""

    def __init__(self, dim: int, eps: float, precision: str):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim))
        self.eps, self.fp32, self.fused = eps, precision != "bf16", precision == "fla_fused"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fused:
            return _fla("fla.modules.norm.layernorm", "rms_norm")(x, 1.0 + self.weight, None, eps=self.eps)
        y = x.float() if self.fp32 else x.to(compute_dtype(x))
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps) * (1.0 + self.weight.to(y.dtype))
        return y.to(x.dtype) if self.fp32 else y


class RMSNormGated(nn.Module):
    """Normalise a head's read, then gate it dimension by dimension. eps is not just a guard: reads are around 1e-3
    rms, close to sqrt(eps), so a weak read stays weak instead of being scaled up to full size."""

    def __init__(self, dim: int, eps: float, precision: str):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps, self.fp32, self.fused = eps, precision != "bf16", precision == "fla_fused"

    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        if self.fused:
            return _fla("fla.modules.norm.layernorm_gated", "rmsnorm_fn")(x=x, weight=self.weight, bias=None, z=gate, eps=self.eps, norm_before_gate=True)
        y = x.float() if self.fp32 else x.to(compute_dtype(x))
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight.to(y.dtype)
        y = y * F.silu(gate.to(y.dtype))
        return y.to(x.dtype) if self.fp32 else y


class FusedConv1d(nn.Conv1d):
    """The depthwise causal convolution and its SiLU together in fla's kernel, on [B, T, D]. The weight is a plain Conv1d's."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _fla("fla.modules.causal_conv1d", "causal_conv1d")(x=x, weight=self.weight.squeeze(1), activation="silu")[0]


class LinearAttention(nn.Module):
    def __init__(self, cfg: Model35Config):
        super().__init__()
        self.Hk, self.Hv = cfg.linear_num_key_heads, cfg.linear_num_value_heads
        self.Dk, self.Dv = cfg.linear_key_head_dim, cfg.linear_value_head_dim
        self.key_dim, self.value_dim = self.Hk * self.Dk, self.Hv * self.Dv
        self.chunk_size, self.precision = cfg.linear_chunk_size, cfg.precision
        conv_dim = 2 * self.key_dim + self.value_dim
        K = cfg.linear_conv_kernel_dim
        conv = FusedConv1d if cfg.precision == "fla_fused" else nn.Conv1d
        self.conv1d = conv(conv_dim, conv_dim, K, groups=conv_dim, padding=K - 1, bias=False)
        self.dt_bias = nn.Parameter(torch.ones(self.Hv))
        self.A_log = nn.Parameter(torch.zeros(self.Hv))       # set in CausalLM35: each head starts at its own decay
        self.norm = RMSNormGated(self.Dv, cfg.rms_norm_eps, cfg.precision)
        self.out_proj = nn.Linear(self.value_dim, cfg.hidden_size, bias=False)
        self.in_proj_qkv = nn.Linear(cfg.hidden_size, conv_dim, bias=False)
        self.in_proj_z = nn.Linear(cfg.hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(cfg.hidden_size, self.Hv, bias=False)
        self.in_proj_a = nn.Linear(cfg.hidden_size, self.Hv, bias=False)

    def _read(self, q, k, v, g, beta, like: torch.Tensor) -> torch.Tensor:
        dt = compute_dtype(like)                # read here, because autocast is off below
        if self.precision == "bf16" and dt == torch.bfloat16:
            return gated_delta_rule(q.to(dt), k.to(dt), v.to(dt), g.to(dt), beta.to(dt), self.chunk_size)
        device_type = like.device.type if like.device.type in ("cuda", "cpu") else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            if self.precision in ("fla_bf16", "fla_fused") and dt == torch.bfloat16:
                return _fla_kernel()(q.to(dt), k.to(dt), v.to(dt), g=g.float(), beta=beta.to(dt),
                                     use_qk_l2norm_in_kernel=True)[0]
            if self.precision.startswith("fla"):
                return _fla_kernel()(q.float(), k.float(), v.float(), g=g.float(), beta=beta.float(),
                                     use_qk_l2norm_in_kernel=True)[0]
            return gated_delta_rule(q.float(), k.float(), v.float(), g.float(), beta.float(), self.chunk_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        qkv = self.in_proj_qkv(x)
        if self.precision == "fla_fused":
            qkv = self.conv1d(qkv)
        else:
            qkv = F.silu(self.conv1d(qkv.transpose(1, 2))[:, :, :T]).transpose(1, 2)
        q, k, v = qkv.split([self.key_dim, self.key_dim, self.value_dim], dim=-1)
        q, k = q.view(B, T, -1, self.Dk), k.view(B, T, -1, self.Dk)
        v = v.view(B, T, -1, self.Dv)
        if self.Hv != self.Hk:
            q = q.repeat_interleave(self.Hv // self.Hk, dim=2)
            k = k.repeat_interleave(self.Hv // self.Hk, dim=2)
        beta = self.in_proj_b(x).sigmoid()
        g = -self.A_log.float().exp() * F.softplus(self.in_proj_a(x).float() + self.dt_bias)     # log decay, always <= 0
        read = self._read(q, k, v, g, beta, x)
        z = self.in_proj_z(x).view(B, T, -1, self.Dv)
        return self.out_proj(self.norm(read, z).reshape(B, T, -1))


class GatedAttention(nn.Module):
    """Causal attention with RMS-normalised Q and K, RoPE on part of each head, and a sigmoid gate on the answer. The gate
    gives a head a way to say "nothing to read here", which softmax alone cannot do."""

    def __init__(self, cfg: Model35Config):
        super().__init__()
        self.H, self.Hkv, self.D = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        h = cfg.hidden_size
        self.q_proj = nn.Linear(h, self.H * self.D * 2, bias=False)      # half query, half gate
        self.k_proj = nn.Linear(h, self.Hkv * self.D, bias=False)
        self.v_proj = nn.Linear(h, self.Hkv * self.D, bias=False)
        self.o_proj = nn.Linear(self.H * self.D, h, bias=False)
        self.q_norm = RMSNorm35(self.D, cfg.rms_norm_eps, cfg.precision)
        self.k_norm = RMSNorm35(self.D, cfg.rms_norm_eps, cfg.precision)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        q, gate = self.q_proj(x).view(B, T, self.H, self.D * 2).chunk(2, dim=-1)
        q = self.q_norm(q).transpose(1, 2)                                          # [B, H, T, D]
        k = self.k_norm(self.k_proj(x).view(B, T, self.Hkv, self.D)).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.Hkv, self.D).transpose(1, 2)
        r = cos.shape[-1]                                                           # RoPE touches the first r dims only
        c, s = cos[None, None].to(q.dtype), sin[None, None].to(q.dtype)
        q = torch.cat([q[..., :r] * c + rotate_half(q[..., :r]) * s, q[..., r:]], -1)
        k = torch.cat([k[..., :r] * c + rotate_half(k[..., :r]) * s, k[..., r:]], -1)
        if x.device.type == "cuda":
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=self.Hkv != self.H)
        else:                                  # CPU / MPS kernels may lack enable_gqa: expand KV heads
            rep = self.H // self.Hkv
            y = F.scaled_dot_product_attention(q, k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1), is_causal=True)
        y = y.transpose(1, 2).reshape(B, T, self.H * self.D)
        return self.o_proj(y * gate.reshape(B, T, -1).sigmoid())


class HybridBlock(nn.Module):
    def __init__(self, cfg: Model35Config, layer_type: str):
        super().__init__()
        self.block_type = layer_type
        if layer_type == LINEAR:
            self.linear_attn = LinearAttention(cfg)
        else:
            self.self_attn = GatedAttention(cfg)
        self.mlp = MLP(cfg)
        self.input_layernorm = RMSNorm35(cfg.hidden_size, cfg.rms_norm_eps, cfg.precision)
        self.post_attention_layernorm = RMSNorm35(cfg.hidden_size, cfg.rms_norm_eps, cfg.precision)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        dt = compute_dtype(x)       # cast each norm's output once here, or autocast casts it again for every projection that reads it
        h = self.input_layernorm(x).to(dt)
        x = x + (self.linear_attn(h) if self.block_type == LINEAR else self.self_attn(h, cos, sin))
        return x + self.mlp(self.post_attention_layernorm(x).to(dt))


class HybridTransformer(nn.Module):
    def __init__(self, cfg: Model35Config):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(HybridBlock(cfg, t) for t in cfg.layer_types)
        self.norm = RMSNorm35(cfg.hidden_size, cfg.rms_norm_eps, cfg.precision)
        rotary = int(cfg.head_dim * cfg.partial_rotary_factor)
        cos, sin = rope_cos_sin(cfg.max_position_embeddings, rotary, cfg.rope_theta, device="cpu")
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        T = input_ids.shape[1]
        assert T <= self.cfg.max_position_embeddings, f"sequence length {T} > max_position_embeddings"
        cos, sin = self.rope_cos[:T], self.rope_sin[:T]
        x = self.embed_tokens(input_ids)
        for layer in self.layers:
            x = layer(x, cos, sin)
        return self.norm(x)


class CausalLM35(CausalLM):
    """Same interface as CausalLM (forward returns hidden states; generate, save_hf and num_params are inherited), so
    train/pretrain.py does not need to know which architecture it is training."""

    def __init__(self, cfg: Model35Config):
        nn.Module.__init__(self)
        self.config = cfg
        self.model = HybridTransformer(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self.apply(self._init_weights35)
        scaled_std = 0.02 / (2 * cfg.num_hidden_layers) ** 0.5        # residual outputs, as in model.py
        for name, p in self.named_parameters():
            if name.endswith(("o_proj.weight", "out_proj.weight", "down_proj.weight")):
                nn.init.normal_(p, mean=0.0, std=scaled_std)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    @staticmethod
    def _init_weights35(m: nn.Module):
        if isinstance(m, (nn.Linear, nn.Conv1d, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, LinearAttention):                          # as transformers does: mostly fast heads at first
            m.A_log.data.copy_(torch.empty_like(m.A_log).uniform_(0.01, 16).log_())

    def flops_per_token(self, seq_len: int) -> float:
        """6N for the matmuls plus attention scores. Rough on purpose: the kernel is a few percent of the matmuls but most of
        a linear layer's training time, so real speed here is far below what this number suggests."""
        cfg = self.config
        n = self.num_params(non_embedding=True) + cfg.vocab_size * cfg.hidden_size
        attn = 12 * cfg.layer_types.count(FULL) * cfg.num_attention_heads * cfg.head_dim * seq_len
        return 6 * n + attn

    @classmethod
    def from_hf(cls, path_or_repo: str, dtype=torch.float32, precision: str = "fp32") -> "CausalLM35":
        """Load a Qwen3.5 checkpoint. transformers handles the file layout, since the state_dict keys are the same."""
        from transformers import AutoModelForCausalLM

        hf = AutoModelForCausalLM.from_pretrained(path_or_repo, dtype=torch.float32)
        model = cls(Model35Config.from_hf_config(hf.config, precision))
        model.load_state_dict(hf.state_dict(), strict=True)
        return model.to(dtype)
