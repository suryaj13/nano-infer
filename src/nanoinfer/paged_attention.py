"""Decode-time paged attention: one query token per sequence, K/V read through block tables.

Interface (the same shape vLLM's PagedAttention v1 takes):

- ``q``            [num_seqs, n_head, head_dim], the new token's query for each sequence
- ``k_cache``      [num_slots, n_kv_head, head_dim], one layer's K memory
- ``v_cache``      same shape as ``k_cache``
- ``block_tables`` [num_seqs, max_blocks] int, logical block i -> physical block id (padding
  past a sequence's last block is never read, so any value works there)
- ``context_lens`` [num_seqs] int, how many tokens each sequence attends over (incl. the new one)

Grouped-query attention: ``n_head`` must be a multiple of ``n_kv_head``, and query head h
reads K/V head ``h // (n_head // n_kv_head)`` (consecutive query heads share a K/V head, as in
``model.expand_kv``). Plain multi-head attention is the case ``n_kv_head == n_head``.

Two backends compute the same thing:

- ``"torch"``: a reference. Turns block tables into slot indices, gathers K/V into a padded
  [num_seqs, max_len] tensor and calls SDPA with a length mask. Simple, but the gather
  materializes a copy of every sequence's whole context in every layer.
- ``"triton"``: a fused kernel. One program per (sequence, head) walks that sequence's block
  table, loads one KV block at a time straight from the cache and keeps a running
  (online) softmax, so nothing is copied and padding is never computed. On CPU it runs
  under Triton's interpreter (``TRITON_INTERPRET=1``), which is how the tests check it; the
  interpreter is for correctness, not speed.
"""

from __future__ import annotations

import math
import os

import torch
import torch.nn.functional as F

BACKENDS = ("torch", "triton")


def _check(q, k_cache, v_cache, block_tables, context_lens, block_size) -> None:
    if q.dim() != 3 or k_cache.dim() != 3:
        raise ValueError("q must be [seqs, heads, dim] and k_cache [slots, heads, dim]")
    if k_cache.shape != v_cache.shape:
        raise ValueError(f"k_cache {tuple(k_cache.shape)} != v_cache {tuple(v_cache.shape)}")
    if q.shape[2] != k_cache.shape[2] or q.shape[1] % k_cache.shape[1]:
        raise ValueError(f"q heads/dim {tuple(q.shape[1:])} don't match cache "
                         f"{tuple(k_cache.shape[1:])}: need the same head_dim and a whole "
                         "number of query heads per K/V head")
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    b = q.shape[0]
    if block_tables.dim() != 2 or block_tables.shape[0] != b or context_lens.shape != (b,):
        raise ValueError("block_tables must be [seqs, max_blocks] and context_lens [seqs]")
    if b and int(context_lens.min()) <= 0:
        raise ValueError("every sequence needs at least one token of context")
    if b and int(context_lens.max()) > block_tables.shape[1] * block_size:
        raise ValueError("a context length runs past the end of its block table")


def paged_attention_torch(q, k_cache, v_cache, block_tables, context_lens, block_size,
                          scale: float | None = None) -> torch.Tensor:
    """Reference paged decode attention: gather through block tables, then masked SDPA."""
    t = int(context_lens.max())
    pos = torch.arange(t, device=q.device)
    # slot of position p = block_tables[seq, p // block_size] * block_size + p % block_size
    blocks = block_tables[:, pos // block_size].long()
    slots = blocks * block_size + pos % block_size  # [b, t]
    mask = pos[None, :] < context_lens[:, None]
    slots = slots.masked_fill(~mask, 0)  # padding positions read slot 0, then get masked
    groups = q.shape[1] // k_cache.shape[1]
    k = k_cache[slots].repeat_interleave(groups, dim=2).transpose(1, 2)  # [b, h, t, d]
    v = v_cache[slots].repeat_interleave(groups, dim=2).transpose(1, 2)
    y = F.scaled_dot_product_attention(q[:, :, None, :], k, v, attn_mask=mask[:, None, None, :],
                                       scale=scale)
    return y[:, :, 0, :]


def paged_attention_triton(q, k_cache, v_cache, block_tables, context_lens, block_size,
                           scale: float | None = None) -> torch.Tensor:
    """Fused Triton paged decode attention (see the module docstring)."""
    if not q.is_cuda and os.environ.get("TRITON_INTERPRET") != "1":
        raise RuntimeError("the triton backend needs a GPU, or TRITON_INTERPRET=1 set before "
                           "nanoinfer's triton kernel is first imported to run it on CPU")
    from ._paged_attention_triton import launch  # lazy: triton is an optional dependency

    return launch(q, k_cache, v_cache, block_tables, context_lens, block_size,
                  scale if scale is not None else 1.0 / math.sqrt(q.shape[-1]))


def paged_attention(q, k_cache, v_cache, block_tables, context_lens, block_size: int,
                    scale: float | None = None, backend: str = "torch") -> torch.Tensor:
    """Attention of each sequence's single query over its paged context. Returns [b, h, d]."""
    if backend not in BACKENDS:
        raise ValueError(f"unknown backend {backend!r}; expected one of {BACKENDS}")
    _check(q, k_cache, v_cache, block_tables, context_lens, block_size)
    if q.shape[0] == 0:
        return q.new_empty(q.shape)
    fn = paged_attention_torch if backend == "torch" else paged_attention_triton
    return fn(q, k_cache, v_cache, block_tables, context_lens, block_size, scale)
