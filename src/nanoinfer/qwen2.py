"""Qwen2 / Qwen2.5 for the paged KV cache: the architecture, and a loader for HF checkpoints.

What differs from the GPT in `model.py`, and where it touches serving:

- rotary positions (RoPE): q and k are rotated by their absolute position before attention, so
  the cache stores K *after* rotation and a cached K/V pair never needs to know its position
- grouped-query attention (GQA): `n_kv_head` K/V heads, each shared by n_head / n_kv_head query
  heads. The cache holds only the K/V heads; the runner expands them when it attends
- RMSNorm, a SwiGLU MLP, biases on q/k/v only

`Qwen2.forward` is the plain full-sequence path (the correctness reference, like GPT's).
`load_qwen2` reads a local checkpoint directory (config.json + *.safetensors) onto a chosen device
and dtype; it never downloads.
`load_stop_tokens` reads the token ids that end a generation from the same directory.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from .model import expand_kv


@dataclass
class Qwen2Config:
    """Defaults are Qwen2.5-0.5B."""

    vocab_size: int = 151936
    n_layer: int = 24
    n_head: int = 14
    n_kv_head: int = 2
    n_embd: int = 896
    n_inner: int = 4864
    rope_theta: float = 1_000_000.0
    norm_eps: float = 1e-6
    tie_embeddings: bool = True

    def __post_init__(self):
        if self.n_embd % self.n_head or self.n_head % self.n_kv_head or self.head_dim % 2:
            raise ValueError(f"bad head layout: n_embd={self.n_embd}, n_head={self.n_head}, "
                             f"n_kv_head={self.n_kv_head}")

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head

    @classmethod
    def from_hf(cls, d: dict) -> Qwen2Config:
        """Translate an HF config.json, refusing variants this model would silently get wrong."""
        if d.get("model_type") != "qwen2":
            raise ValueError(f"expected model_type 'qwen2', got {d.get('model_type')!r}")
        if d.get("hidden_act", "silu") != "silu":
            raise ValueError(f"unsupported hidden_act {d['hidden_act']!r}")
        if d.get("use_sliding_window"):
            raise ValueError("sliding-window attention is not supported")
        # transformers 5 nests rope settings in rope_parameters; older checkpoints (including the
        # published Qwen2.5 ones) have a top-level rope_theta and an optional rope_scaling
        rope = d.get("rope_parameters") or d.get("rope_scaling") or {}
        rope_type = rope.get("rope_type", rope.get("type", "default"))
        if rope_type != "default":
            raise ValueError(f"unsupported rope type {rope_type!r}")
        theta = rope.get("rope_theta", d.get("rope_theta"))
        if theta is None:
            raise ValueError("config has no rope_theta")
        return cls(vocab_size=d["vocab_size"], n_layer=d["num_hidden_layers"],
                   n_head=d["num_attention_heads"], n_kv_head=d["num_key_value_heads"],
                   n_embd=d["hidden_size"], n_inner=d["intermediate_size"], rope_theta=theta,
                   norm_eps=d["rms_norm_eps"], tie_embeddings=d.get("tie_word_embeddings", False))


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight, self.eps = nn.Parameter(torch.ones(dim)), eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.float()  # the mean of squares loses too much precision in half types
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * y.to(x.dtype)


def rope_cos_sin(pos: torch.Tensor, dim: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    """cos and sin of pos * theta^(-2i/dim), each [len(pos), dim / 2]."""
    freq = theta ** -(torch.arange(0, dim, 2, device=pos.device).float() / dim)
    angle = pos[:, None].float() * freq
    return angle.cos(), angle.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate x [..., tokens, heads, dim] by its tokens' positions.

    Each pair (x[i], x[i + dim/2]) is a 2-D point turned by angle i. This is HF's pairing; the
    RoPE paper pairs neighbours (x[2i], x[2i+1]), and weights trained one way need the same way.
    """
    a, b = x.chunk(2, dim=-1)
    cos, sin = cos[:, None, :].to(x.dtype), sin[:, None, :].to(x.dtype)
    return torch.cat([a * cos - b * sin, a * sin + b * cos], dim=-1)


class Qwen2Block(nn.Module):
    def __init__(self, cfg: Qwen2Config):
        super().__init__()
        self.cfg = cfg
        kv_dim = cfg.n_kv_head * cfg.head_dim
        self.ln1 = RMSNorm(cfg.n_embd, cfg.norm_eps)
        self.q = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.k = nn.Linear(cfg.n_embd, kv_dim)
        self.v = nn.Linear(cfg.n_embd, kv_dim)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.ln2 = RMSNorm(cfg.n_embd, cfg.norm_eps)
        self.gate = nn.Linear(cfg.n_embd, cfg.n_inner, bias=False)
        self.up = nn.Linear(cfg.n_embd, cfg.n_inner, bias=False)
        self.down = nn.Linear(cfg.n_inner, cfg.n_embd, bias=False)

    def attn_inputs(self, x: torch.Tensor, rope):
        """q [..., tokens, n_head, d] and k, v [..., tokens, n_kv_head, d], RoPE applied."""
        x, d = self.ln1(x), self.cfg.head_dim
        q, k, v = (f(x).unflatten(-1, (-1, d)) for f in (self.q, self.k, self.v))
        return apply_rope(q, *rope), apply_rope(k, *rope), v

    def mlp(self, x: torch.Tensor) -> torch.Tensor:
        x = self.ln2(x)
        return self.down(F.silu(self.gate(x)) * self.up(x))

    def forward(self, x: torch.Tensor, rope) -> torch.Tensor:
        q, k, v = self.attn_inputs(x, rope)  # [b, t, heads, d]
        k, v = expand_kv(k, self.cfg), expand_kv(v, self.cfg)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                           v.transpose(1, 2), is_causal=True)
        x = x + self.proj(y.transpose(1, 2).flatten(-2))
        return x + self.mlp(x)


class Qwen2(nn.Module):
    def __init__(self, cfg: Qwen2Config):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.blocks = nn.ModuleList(Qwen2Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = RMSNorm(cfg.n_embd, cfg.norm_eps)
        self.lm_head = None if cfg.tie_embeddings else nn.Linear(cfg.n_embd, cfg.vocab_size, False)

    def embed(self, ids: torch.Tensor, pos: torch.Tensor):
        return self.wte(ids), rope_cos_sin(pos, self.cfg.head_dim, self.cfg.rope_theta)

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        x = self.ln_f(x)
        return x @ self.wte.weight.T if self.lm_head is None else self.lm_head(x)

    def forward(self, idx: torch.Tensor):
        """Logits for a batch of equal-length sequences; the None mirrors GPT's unused loss."""
        x, rope = self.embed(idx, torch.arange(idx.shape[1], device=idx.device))
        for blk in self.blocks:
            x = blk(x, rope)
        return self.logits(x), None


_TOP = {"model.embed_tokens": "wte", "model.norm": "ln_f", "lm_head": "lm_head"}
_LAYER = {"input_layernorm": "ln1", "post_attention_layernorm": "ln2", "self_attn.q_proj": "q",
          "self_attn.k_proj": "k", "self_attn.v_proj": "v", "self_attn.o_proj": "proj",
          "mlp.gate_proj": "gate", "mlp.up_proj": "up", "mlp.down_proj": "down"}


def hf_to_nano(name: str) -> str:
    """model.layers.3.self_attn.q_proj.weight -> blocks.3.q.weight"""
    module, _, kind = name.rpartition(".")
    if module in _TOP:
        return f"{_TOP[module]}.{kind}"
    m = re.fullmatch(r"model\.layers\.(\d+)\.(.+)", module)
    if m and m[2] in _LAYER:
        return f"blocks.{m[1]}.{_LAYER[m[2]]}.{kind}"
    raise ValueError(f"unexpected tensor {name!r} in checkpoint")


_DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def checkpoint_dtype(cfg: dict) -> torch.dtype:
    """The dtype a checkpoint was saved in, from config.json (Qwen2.5 ships bfloat16).

    transformers 5 writes it as `dtype`, older versions as `torch_dtype`; HF falls back to
    float32 when neither is set, and so does this.
    """
    name = cfg.get("dtype", cfg.get("torch_dtype")) or "float32"
    if name not in _DTYPES:
        raise ValueError(f"unsupported checkpoint dtype {name!r}; expected one of {list(_DTYPES)}")
    return _DTYPES[name]


def load_qwen2(path: str | Path, dtype: torch.dtype | str = torch.float32,
               device: torch.device | str = "cpu") -> Qwen2:
    """Load a local HF Qwen2 checkpoint directory, single-file or sharded.

    `dtype="auto"` keeps the checkpoint's own dtype instead of upcasting to float32. Tensors are
    read straight onto `device`, so a GPU load never holds a second full copy in host memory,
    and the serving engine follows the model there (see model_runner).

    Every parameter must be present with the right shape: a missing, extra or misshapen tensor
    raises rather than leaving part of the model at its random initialisation.
    """
    from safetensors.torch import load_file  # optional dep: pip install -e ".[hf]"

    path = Path(path)
    raw = json.loads((path / "config.json").read_text())
    cfg = Qwen2Config.from_hf(raw)
    if dtype == "auto":
        dtype = checkpoint_dtype(raw)
    elif isinstance(dtype, str) or not dtype.is_floating_point:
        raise ValueError(f"dtype must be a floating torch.dtype or 'auto', got {dtype!r}")
    device = torch.device(device)
    if device.type == "meta":
        raise ValueError("load to a real device; build Qwen2(cfg) under torch.device('meta') "
                         "for a weightless model")
    index = path / "model.safetensors.index.json"
    if index.exists():
        files = sorted(set(json.loads(index.read_text())["weight_map"].values()))
    else:
        files = ["model.safetensors"]
    state = {}
    for f in files:
        state |= {hf_to_nano(k): t.to(dtype)
                  for k, t in load_file(path / f, device=str(device)).items()}
    if cfg.tie_embeddings:
        state.pop("lm_head.weight", None)  # some exports write the tied copy out as well
    with torch.device("meta"):  # no point allocating and initialising weights we replace
        model = Qwen2(cfg)
    model.load_state_dict(state, assign=True)
    return model.eval()


def load_stop_tokens(path: str | Path) -> frozenset[int]:
    """The `eos_token_id`s of a local HF checkpoint, to pass as `stop_tokens` when serving.

    generation_config.json wins over config.json because it can list several: a chat model has to
    stop at its end-of-turn token as well as at end-of-text, and config.json usually names only
    one of them. Empty if neither file sets one (then only the length limit ends a request).
    """
    for name in ("generation_config.json", "config.json"):
        file = Path(path) / name
        eos = json.loads(file.read_text()).get("eos_token_id") if file.exists() else None
        if eos is not None:
            return frozenset([eos] if isinstance(eos, int) else eos)
    return frozenset()
