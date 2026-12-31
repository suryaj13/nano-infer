"""A small GPT (pre-LayerNorm, learned positions, tied embeddings) written to be easy to serve.

`GPT.forward` is the plain full-sequence path used for training and as the correctness
reference. `model_runner.py` serves the same weights through the paged KV cache.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class GPTConfig:
    vocab_size: int = 65
    block_size: int = 256  # max positions (prompt + generated)
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head

    @property
    def n_kv_head(self) -> int:
        return self.n_head  # plain multi-head attention: one K/V head per query head


def gather_rows(t: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """`t[idx]` for a cache tensor [rows, ...] and an integer index of any shape.

    Same result as advanced indexing, through `index_select` on the flattened index, which
    PyTorch's CPU kernels run 2-3x faster for paged-attention gathers (scripts/bench_serving.py).
    Used by every paged-attention gather in model_runner.py and cuda_graph.py.
    """
    return t.index_select(0, idx.reshape(-1)).view(*idx.shape, *t.shape[1:])


def expand_kv(x: torch.Tensor, cfg) -> torch.Tensor:
    """[..., n_kv_head, head_dim] -> [..., n_head, head_dim]: each K/V head serves a group of
    consecutive query heads (grouped-query attention). A no-op for plain multi-head attention."""
    groups = cfg.n_head // cfg.n_kv_head
    return x if groups == 1 else x.repeat_interleave(groups, dim=-2)


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd)
        self.out = nn.Linear(4 * cfg.n_embd, cfg.n_embd)
        self.cfg = cfg

    def attn_inputs(self, x: torch.Tensor, rope=None):
        """q, k, v as [..., tokens, n_head, head_dim]. `rope` is unused: positions are in x."""
        shape = (*x.shape[:-1], self.cfg.n_head, self.cfg.head_dim)
        return (z.view(shape) for z in self.qkv(self.ln1(x)).split(self.cfg.n_embd, dim=-1))

    def mlp(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(F.gelu(self.fc(self.ln2(x)), approximate="tanh"))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        q, k, v = (z.transpose(1, 2) for z in self.attn_inputs(x))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(y.transpose(1, 2).reshape(b, t, c))
        return x + self.mlp(x)


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.wpe = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.apply(self._init)
        for name, p in self.named_parameters():
            if name.endswith(("proj.weight", "out.weight")):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def embed(self, ids: torch.Tensor, pos: torch.Tensor):
        """Token states plus whatever `attn_inputs` needs to know about positions (nothing here)."""
        return self.wte(ids) + self.wpe(pos), None

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.ln_f(x) @ self.wte.weight.T  # tied embeddings

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        t = idx.shape[1]
        x, _ = self.embed(idx, torch.arange(t, device=idx.device))
        for blk in self.blocks:
            x = blk(x)
        logits = self.logits(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters()) - self.wpe.weight.numel()


class CharTokenizer:
    def __init__(self, chars: str):
        self.chars = chars
        self.stoi = {c: i for i, c in enumerate(chars)}

    def encode(self, s: str) -> list[int]:
        return [self.stoi[c] for c in s if c in self.stoi]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.chars[i] for i in ids)


def save(model: GPT, tok: CharTokenizer, path: str, meta: dict | None = None) -> None:
    torch.save({"config": asdict(model.cfg), "state": model.state_dict(), "chars": tok.chars,
                "meta": meta or {}}, path)


def load(path: str) -> tuple[GPT, CharTokenizer, dict]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = GPT(GPTConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["state"])
    model.eval()
    return model, CharTokenizer(ckpt["chars"]), ckpt.get("meta", {})
