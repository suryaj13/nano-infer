"""Triton kernel behind ``paged_attention(..., backend="triton")``. Imported lazily.

Grid: one program per (sequence, query head). A program holds its query vector in registers
and walks the sequence's block table one KV block at a time, reading the K/V head its query
head shares (``head // GROUPS``):

    for each logical block j < ceil(context_len / block_size):
        phys = block_tables[seq, j]
        K, V = cache rows phys*block_size .. phys*block_size + block_size - 1   (one load each)
        scores = K @ q * scale, positions past context_len set to -inf
        online softmax: rescale the running max / denominator / weighted-V accumulator

So each K/V row is read exactly once, straight from wherever its block lives, and the
[seqs, max_len] gathered copy the torch reference builds never exists. Accumulation is fp32
whatever the cache dtype. This is the PagedAttention v1 shape; v2 additionally splits long
contexts across programs and reduces the partial softmaxes, which matters on a GPU when
there are few sequences but long contexts.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _paged_decode_kernel(
    Q, K, V, O, BT, LENS, scale,
    stride_qb, stride_qh, stride_kt, stride_kh, stride_bt, stride_ob, stride_oh,
    GROUPS: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_SIZE: tl.constexpr,
    BLOCK_D: tl.constexpr, BLOCK_T: tl.constexpr,
):
    seq = tl.program_id(0)
    head = tl.program_id(1)
    kv_head = head // GROUPS  # grouped-query attention: consecutive query heads share K/V
    ctx = tl.load(LENS + seq)

    d = tl.arange(0, BLOCK_D)
    d_ok = d < HEAD_DIM  # head_dim padded up to a power of two
    q = tl.load(Q + seq * stride_qb + head * stride_qh + d, mask=d_ok, other=0.0).to(tl.float32)

    t = tl.arange(0, BLOCK_T)
    t_ok = t < BLOCK_SIZE  # block_size padded up to a power of two

    m_i = tl.zeros([], dtype=tl.float32) - float("inf")  # running max of scores
    l_i = tl.zeros([], dtype=tl.float32)  # running softmax denominator
    acc = tl.zeros([BLOCK_D], dtype=tl.float32)  # running sum of p * v

    for j in range(tl.cdiv(ctx, BLOCK_SIZE)):
        phys = tl.load(BT + seq * stride_bt + j).to(tl.int64)
        valid = t_ok & (j * BLOCK_SIZE + t < ctx)
        rows = (phys * BLOCK_SIZE + t)[:, None] * stride_kt + kv_head * stride_kh + d[None, :]
        tile_ok = valid[:, None] & d_ok[None, :]

        k = tl.load(K + rows, mask=tile_ok, other=0.0).to(tl.float32)  # [BLOCK_T, BLOCK_D]
        s = tl.sum(k * q[None, :], axis=1) * scale
        s = tl.where(valid, s, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(s, axis=0))
        p = tl.exp(s - m_new)
        alpha = tl.exp(m_i - m_new)  # 0 on the first block (m_i = -inf); ctx >= 1 so m_new is finite
        v = tl.load(V + rows, mask=tile_ok, other=0.0).to(tl.float32)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        m_i = m_new

    out = acc / l_i
    tl.store(O + seq * stride_ob + head * stride_oh + d, out.to(O.dtype.element_ty), mask=d_ok)


def launch(q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
           block_tables: torch.Tensor, context_lens: torch.Tensor, block_size: int,
           scale: float) -> torch.Tensor:
    q = q.contiguous()
    if k_cache.stride(-1) != 1 or v_cache.stride() != k_cache.stride():
        raise ValueError("k_cache and v_cache must share strides with a contiguous last dim")
    block_tables = block_tables.to(torch.int32).contiguous()
    context_lens = context_lens.to(torch.int32).contiguous()
    b, h, dim = q.shape
    out = torch.empty_like(q)
    _paged_decode_kernel[(b, h)](
        q, k_cache, v_cache, out, block_tables, context_lens, scale,
        q.stride(0), q.stride(1), k_cache.stride(0), k_cache.stride(1),
        block_tables.stride(0), out.stride(0), out.stride(1),
        GROUPS=h // k_cache.shape[1], HEAD_DIM=dim, BLOCK_SIZE=block_size,
        BLOCK_D=triton.next_power_of_2(dim), BLOCK_T=triton.next_power_of_2(block_size),
    )
    return out
