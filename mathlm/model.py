"""Qwen3-compatible decoder-only transformer, written from scratch.

Why from scratch: this is the piece you are supposed to understand line by line.
Why Qwen3-compatible: an HF-compatible checkpoint means vLLM / TRL / lm-eval all load it
with zero glue. The vocabulary is a separate choice: the student uses a trimmed copy of the
teachers' tokenizer (Qwen3.5 / 3.6 / 3.8; see data/build_vocab.py and vocab.py), so OPD can
compare next-token distributions token by token through a fixed id map.

Numerical parity with `transformers.Qwen3ForCausalLM` (and Qwen2ForCausalLM via
`qk_norm=False, attention_bias=True`) is checked in tests/test_model_matches_hf.py.

Module names mirror the HF layout exactly, so `state_dict()` keys are identical:
    model.embed_tokens.weight
    model.layers.{i}.self_attn.{q,k,v,o}_proj.weight
    model.layers.{i}.self_attn.{q,k}_norm.weight        (qwen3 only)
    model.layers.{i}.mlp.{gate,up,down}_proj.weight
    model.layers.{i}.input_layernorm.weight
    model.layers.{i}.post_attention_layernorm.weight
    model.norm.weight
    lm_head.weight                                      (absent when tied)
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, fields

import torch
import torch.nn as nn
import torch.nn.functional as F

# Full tokenizer of the Qwen3.5 / 3.6 / 3.8 teachers (also the ids in the admitted release). The student
# vocab is a subset with its own ids: read them from the student tokenizer, not from these constants.
# Qwen2.5 / Qwen3 checkpoints use a third tokenizer (151,936 ids); from_hf reads the vocab from
# config.json, which is how the parity test still checks this architecture against Qwen3-0.6B.
QWEN_VOCAB = 248_320      # padded vocab size (len(tokenizer) = 248,077)
QWEN_EOS = 248_044        # <|endoftext|>: document separator for base models
QWEN_IM_END = 248_046     # <|im_end|>: end of a chat turn


# --------------------------------------------------------------------------- config
@dataclass
class ModelConfig:
    vocab_size: int = QWEN_VOCAB
    hidden_size: int = 512
    intermediate_size: int = 1408
    num_hidden_layers: int = 8
    num_attention_heads: int = 8
    num_key_value_heads: int = 2
    head_dim: int = 64
    max_position_embeddings: int = 4096
    rope_theta: float = 1_000_000.0
    rms_norm_eps: float = 1e-6
    tie_word_embeddings: bool = True
    attention_bias: bool = False   # True for Qwen2.5-style checkpoints
    qk_norm: bool = True           # True for Qwen3-style checkpoints

    @property
    def model_type(self) -> str:
        return "qwen3" if self.qk_norm else "qwen2"

    @classmethod
    def from_dict(cls, d: dict) -> "ModelConfig":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})

    @classmethod
    def from_hf_config(cls, hf: dict) -> "ModelConfig":
        mt = hf.get("model_type", "qwen3")
        heads = hf["num_attention_heads"]
        return cls(
            vocab_size=hf["vocab_size"],
            hidden_size=hf["hidden_size"],
            intermediate_size=hf["intermediate_size"],
            num_hidden_layers=hf["num_hidden_layers"],
            num_attention_heads=heads,
            num_key_value_heads=hf.get("num_key_value_heads", heads),
            head_dim=hf.get("head_dim") or hf["hidden_size"] // heads,
            max_position_embeddings=hf.get("max_position_embeddings", 4096),
            rope_theta=hf.get("rope_theta", 1e6),
            rms_norm_eps=hf.get("rms_norm_eps", 1e-6),
            tie_word_embeddings=hf.get("tie_word_embeddings", False),
            attention_bias=hf.get("attention_bias", mt == "qwen2"),
            qk_norm=(mt == "qwen3"),
        )

    def to_hf_config(self, eos_token_id: int | None = QWEN_EOS) -> dict:
        arch = "Qwen3ForCausalLM" if self.qk_norm else "Qwen2ForCausalLM"
        return dict(
            architectures=[arch],
            model_type=self.model_type,
            vocab_size=self.vocab_size,
            hidden_size=self.hidden_size,
            intermediate_size=self.intermediate_size,
            num_hidden_layers=self.num_hidden_layers,
            num_attention_heads=self.num_attention_heads,
            num_key_value_heads=self.num_key_value_heads,
            head_dim=self.head_dim,
            max_position_embeddings=self.max_position_embeddings,
            rope_theta=self.rope_theta,
            rms_norm_eps=self.rms_norm_eps,
            tie_word_embeddings=self.tie_word_embeddings,
            attention_bias=self.attention_bias,
            hidden_act="silu",
            attention_dropout=0.0,
            initializer_range=0.02,
            use_cache=True,
            use_sliding_window=False,
            sliding_window=None,
            max_window_layers=self.num_hidden_layers,
            bos_token_id=eos_token_id,
            eos_token_id=eos_token_id,
            dtype="bfloat16",
        )


# --------------------------------------------------------------------------- blocks
class RMSNorm(nn.Module):
    """Same arithmetic as Qwen3RMSNorm: normalise in fp32, scale in the input dtype."""

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * xf.to(dtype)


def rope_cos_sin(seq_len: int, head_dim: int, theta: float, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Non-interleaved (rotate_half) RoPE tables, shape [seq_len, head_dim], fp32."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)                 # [T, D/2]
    emb = torch.cat([freqs, freqs], dim=-1)          # [T, D]
    return emb.cos(), emb.sin()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    # q, k: [B, H, T, D]; cos, sin: [T, D] -> broadcast over batch and heads
    cos = cos[None, None].to(q.dtype)
    sin = sin[None, None].to(q.dtype)
    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        H, Hkv, D = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        assert H % Hkv == 0, "num_attention_heads must be a multiple of num_key_value_heads"
        self.H, self.Hkv, self.D = H, Hkv, D
        self.q_proj = nn.Linear(cfg.hidden_size, H * D, bias=cfg.attention_bias)
        self.k_proj = nn.Linear(cfg.hidden_size, Hkv * D, bias=cfg.attention_bias)
        self.v_proj = nn.Linear(cfg.hidden_size, Hkv * D, bias=cfg.attention_bias)
        self.o_proj = nn.Linear(H * D, cfg.hidden_size, bias=False)
        self.qk_norm = cfg.qk_norm
        if cfg.qk_norm:
            self.q_norm = RMSNorm(D, cfg.rms_norm_eps)
            self.k_norm = RMSNorm(D, cfg.rms_norm_eps)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.H, self.D)
        k = self.k_proj(x).view(B, T, self.Hkv, self.D)
        v = self.v_proj(x).view(B, T, self.Hkv, self.D)
        if self.qk_norm:                       # per-head RMSNorm *before* RoPE, as in Qwen3
            q, k = self.q_norm(q), self.k_norm(k)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)   # [B, H, T, D]
        q, k = apply_rope(q, k, cos, sin)

        if x.device.type == "cuda":
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=self.Hkv != self.H)
        else:                                  # CPU / MPS kernels may lack enable_gqa: expand KV heads
            if self.Hkv != self.H:
                rep = self.H // self.Hkv
                k = k.repeat_interleave(rep, dim=1)
                v = v.repeat_interleave(rep, dim=1)
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).reshape(B, T, self.H * self.D)
        return self.o_proj(y)


class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.self_attn = Attention(cfg)
        self.mlp = MLP(cfg)
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), cos, sin)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class Transformer(nn.Module):
    """Mirrors HF's inner `model`: embeddings -> blocks -> final norm. Returns hidden states."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(Block(cfg) for _ in range(cfg.num_hidden_layers))
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        cos, sin = rope_cos_sin(cfg.max_position_embeddings, cfg.head_dim, cfg.rope_theta, device="cpu")
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        B, T = input_ids.shape
        assert T <= self.cfg.max_position_embeddings, f"sequence length {T} > max_position_embeddings"
        cos, sin = self.rope_cos[:T], self.rope_sin[:T]
        x = self.embed_tokens(input_ids)
        for layer in self.layers:
            x = layer(x, cos, sin)
        return self.norm(x)


class CausalLM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.config = cfg
        self.model = Transformer(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self.apply(self._init_weights)
        # residual-branch output projections get a depth-scaled init (GPT-2 / nanoGPT recipe)
        scaled_std = 0.02 / math.sqrt(2 * cfg.num_hidden_layers)
        for name, p in self.named_parameters():
            if name.endswith("o_proj.weight") or name.endswith("down_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=scaled_std)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    @staticmethod
    def _init_weights(m: nn.Module):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    # ---- forward -----------------------------------------------------------------
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Returns final hidden states [B, T, H]. Pair with losses.chunked_cross_entropy
        so the [B, T, vocab] logits tensor is never materialised in full."""
        return self.model(input_ids)

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden)

    def forward_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.model(input_ids))

    # ---- utilities ---------------------------------------------------------------
    def num_params(self, non_embedding: bool = False) -> int:
        n = sum(p.numel() for p in self.parameters())   # tied weights are counted once
        if non_embedding:
            n -= self.model.embed_tokens.weight.numel()
            if not self.config.tie_word_embeddings:
                n -= self.lm_head.weight.numel()
        return n

    def flops_per_token(self, seq_len: int) -> float:
        """Approximate training FLOPs per token: 6N for the matmuls plus attention scores."""
        cfg = self.config
        n = self.num_params(non_embedding=True) + cfg.vocab_size * cfg.hidden_size   # lm_head matmul is real work
        attn = 12 * cfg.num_hidden_layers * cfg.num_attention_heads * cfg.head_dim * seq_len
        return 6 * n + attn

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int, temperature: float = 1.0,
                 top_k: int | None = None, eos_id: int | None = None) -> torch.Tensor:
        """Minimal sampler without KV cache: fine for printing a few samples during pretraining.
        Use the exported HF checkpoint (and vLLM) for anything heavier."""
        idx = input_ids
        for _ in range(max_new_tokens):
            ctx = idx[:, -self.config.max_position_embeddings:]
            logits = self.forward_logits(ctx)[:, -1, :].float()
            if temperature <= 0:
                nxt = logits.argmax(-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = -float("inf")
                nxt = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
            idx = torch.cat([idx, nxt], dim=1)
            if eos_id is not None and bool((nxt == eos_id).all()):
                break
        return idx

    # ---- HF interop ----------------------------------------------------------------
    def hf_state_dict(self) -> dict[str, torch.Tensor]:
        sd = {k: v for k, v in self.state_dict().items()}
        if self.config.tie_word_embeddings:
            sd.pop("lm_head.weight", None)     # HF stores tied weights once; safetensors forbids shared tensors
        return sd

    def save_hf(self, out_dir: str, tokenizer_name_or_path: str | None = None, dtype=torch.bfloat16) -> None:
        """Write config.json + model.safetensors (+ tokenizer) loadable by transformers / vLLM."""
        from safetensors.torch import save_file

        os.makedirs(out_dir, exist_ok=True)
        tok, eos = None, (QWEN_EOS if self.config.vocab_size == QWEN_VOCAB else None)
        if tokenizer_name_or_path:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(tokenizer_name_or_path)
            assert len(tok) <= self.config.vocab_size, (
                f"tokenizer {tokenizer_name_or_path} has {len(tok)} tokens but the model's vocab_size is "
                f"{self.config.vocab_size}")
            eos = tok.convert_tokens_to_ids("<|endoftext|>")
        with open(os.path.join(out_dir, "config.json"), "w") as f:
            json.dump(self.to_hf_config_with_version(eos), f, indent=2)
        sd = {k: v.detach().to("cpu", dtype).contiguous() for k, v in self.hf_state_dict().items()}
        save_file(sd, os.path.join(out_dir, "model.safetensors"), metadata={"format": "pt"})
        with open(os.path.join(out_dir, "mathlm_config.json"), "w") as f:
            json.dump(asdict(self.config), f, indent=2)
        if tok is not None:
            tok.save_pretrained(out_dir)

    def to_hf_config_with_version(self, eos_token_id: int | None = QWEN_EOS) -> dict:
        d = self.config.to_hf_config(eos_token_id)
        try:
            import transformers

            d["transformers_version"] = transformers.__version__
        except ImportError:
            pass
        return d

    @classmethod
    def from_hf(cls, path_or_repo: str, dtype=torch.float32) -> "CausalLM":
        """Load a Qwen2 / Qwen3 HF checkpoint (local dir or hub id) into this implementation."""
        from safetensors.torch import load_file

        path = path_or_repo
        if not os.path.isdir(path):
            from huggingface_hub import snapshot_download

            path = snapshot_download(path_or_repo, allow_patterns=["*.json", "*.safetensors", "*.txt"])
        with open(os.path.join(path, "config.json")) as f:
            hf_cfg = json.load(f)
        cfg = ModelConfig.from_hf_config(hf_cfg)
        model = cls(cfg)

        index = os.path.join(path, "model.safetensors.index.json")
        if os.path.exists(index):
            with open(index) as f:
                shard_files = sorted(set(json.load(f)["weight_map"].values()))
        else:
            shard_files = ["model.safetensors"]
        sd: dict[str, torch.Tensor] = {}
        for sf in shard_files:
            sd.update(load_file(os.path.join(path, sf)))
        missing, unexpected = model.load_state_dict(sd, strict=False)
        missing = [k for k in missing if not (cfg.tie_word_embeddings and k == "lm_head.weight")]
        assert not missing, f"missing weights: {missing}"
        assert not unexpected, f"unexpected weights: {unexpected}"
        return model.to(dtype)


def model_from_dict(d: dict) -> CausalLM:
    """Build the architecture a config dict names: `arch: qwen3_5` is the hybrid in model35.py, otherwise Qwen3 / Qwen2 here."""
    if d.get("arch") == "qwen3_5":
        from .model35 import CausalLM35, Model35Config

        return CausalLM35(Model35Config.from_dict(d))
    return CausalLM(ModelConfig.from_dict(d))


def build_model(model_cfg: str | dict | ModelConfig, overrides: dict | None = None) -> CausalLM:
    """Accepts a ModelConfig, a dict, or a path to a YAML/JSON file with config fields. `overrides` wins over the file."""
    if isinstance(model_cfg, ModelConfig):
        model_cfg = asdict(model_cfg)
    if isinstance(model_cfg, str):
        with open(model_cfg) as f:
            if model_cfg.endswith(".json"):
                model_cfg = json.load(f)
            else:
                import yaml

                model_cfg = yaml.safe_load(f)
    return model_from_dict({**model_cfg, **(overrides or {})})
