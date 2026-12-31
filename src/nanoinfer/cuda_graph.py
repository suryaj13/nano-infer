"""Fixed-shape decode, ready for CUDA graph capture.

A decode step for a small model is mostly launch overhead: dozens of tiny kernels per layer, each
costing a few microseconds of CPU time to launch while the GPU waits. A CUDA graph records the
whole step once and replays it with one launch. The price is that a graph is frozen: the same
kernels, the same tensor shapes, the same memory addresses on every replay. The eager decode path
in `model_runner.py` breaks all three, since the batch size changes as requests come and go, the
gather width tracks the longest sequence, and fresh index tensors are made every step.

`DecodeGraphs` builds the decode step so it can be frozen, the way vLLM does it:

- **Batch-size buckets.** Graphs exist only for a few batch sizes (1, 2, 4, 8, 16, 24, ...). A
  batch of 5 runs in the size-8 graph; the 3 padding rows feed token 0 at position 0, write
  their K/V to a reserved padding slot (`PagedKVCache(pad_slot=True)`) and their logits are
  dropped. Bigger batches than the largest bucket fall back to eager decode.
- **A fixed context width.** Every row gathers `max_model_len` cache rows. Positions past a
  row's length point at the padding slot and are masked out. This makes attention cost scale with
  `max_model_len` rather than the batch's longest sequence: the gap a paged attention kernel
  closes, since it reads only each sequence's real blocks.
- **Static buffers.** Each bucket owns its input tensors (tokens, positions, write slots, gather
  rows). A step copies new values *into* them, so the addresses a graph recorded stay valid.

On CUDA each bucket is captured into a `torch.cuda.CUDAGraph` on first use (or all at once with
`capture_all`) and replayed after that. Elsewhere the same fixed-shape function runs eagerly. That
is how CPU tests check the static path gives the same logits as eager decode; capture itself
only exists on a GPU.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from .model import expand_kv, gather_rows
from .sequence import Sequence

if TYPE_CHECKING:
    from .model_runner import Model, PagedKVCache


def default_batch_sizes(max_num_seqs: int) -> list[int]:
    """vLLM's capture sizes: 1, 2, 4, then every multiple of 8, up to `max_num_seqs` (included)."""
    if max_num_seqs < 1:
        raise ValueError(f"max_num_seqs must be >= 1, got {max_num_seqs}")
    sizes = [s for s in (1, 2, 4) if s < max_num_seqs]
    sizes += list(range(8, max_num_seqs, 8))
    return sizes + [max_num_seqs]


class DecodeGraphs:
    """Decode through fixed-shape buffers, one set per batch-size bucket (see module docstring)."""

    def __init__(self, model: Model, cache: PagedKVCache, max_model_len: int,
                 batch_sizes: list[int] | tuple[int, ...] = (1, 2, 4, 8, 16, 32)):
        if cache.pad_slot is None:
            raise ValueError("DecodeGraphs needs a cache built with PagedKVCache(pad_slot=True): "
                             "padding rows must write somewhere no sequence owns")
        if max_model_len < 1:
            raise ValueError(f"max_model_len must be >= 1, got {max_model_len}")
        max_pos = getattr(model.cfg, "block_size", None)  # GPT's learned position table
        if max_pos is not None and max_model_len > max_pos:
            raise ValueError(f"max_model_len {max_model_len} is past the model's {max_pos} "
                             "positions")
        sizes = sorted(set(batch_sizes))
        if not sizes or sizes[0] < 1:
            raise ValueError(f"batch sizes must be positive, got {list(batch_sizes)}")
        self.model, self.cache = model, cache
        self.max_model_len, self.batch_sizes = max_model_len, sizes
        self.device = cache.device
        self.use_graphs = self.device.type == "cuda"
        self.bufs: dict[int, dict[str, torch.Tensor]] = {}
        self.graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._pool = None  # one memory pool shared by every captured graph
        self.num_steps = 0  # decode steps run through a bucket (replayed, or eager off-GPU)

    @property
    def max_batch_size(self) -> int:
        return self.batch_sizes[-1]

    def bucket(self, batch_size: int) -> int | None:
        """The smallest bucket that holds `batch_size` rows, or None if none does."""
        return next((s for s in self.batch_sizes if s >= batch_size), None)

    def can_run(self, seqs: list[Sequence]) -> bool:
        """Whether this batch fits a bucket: not too many rows, no row past max_model_len."""
        return (0 < len(seqs) <= self.max_batch_size
                and max(s.num_tokens for s in seqs) <= self.max_model_len)

    def _alloc(self, size: int) -> dict[str, torch.Tensor]:
        dev, pad = self.device, self.cache.pad_slot
        return {
            "tokens": torch.zeros(size, dtype=torch.long, device=dev),
            "pos": torch.zeros(size, dtype=torch.long, device=dev),
            "slots": torch.full((size,), pad, dtype=torch.long, device=dev),
            "gather": torch.full((size, self.max_model_len), pad, dtype=torch.long, device=dev),
            "cols": torch.arange(self.max_model_len, device=dev),
        }

    @torch.no_grad()
    def _forward(self, buf: dict[str, torch.Tensor]) -> None:
        """One decode step on fixed-shape inputs; writes buf["logits"]. Every op here only reads
        the buffers and writes the cache, so the same calls can be recorded into a graph."""
        m, cache = self.model, self.cache
        x, rope = m.embed(buf["tokens"], buf["pos"])
        mask = (buf["cols"][None, :] <= buf["pos"][:, None])[:, None, None, :]  # [B, 1, 1, T]
        for li, blk in enumerate(m.blocks):
            q, k, v = blk.attn_inputs(x, rope)  # [B, h, d]
            cache.k[li][buf["slots"]], cache.v[li][buf["slots"]] = k, v
            kk = expand_kv(gather_rows(cache.k[li], buf["gather"]), m.cfg).transpose(1, 2)
            vv = expand_kv(gather_rows(cache.v[li], buf["gather"]), m.cfg).transpose(1, 2)
            y = F.scaled_dot_product_attention(q[:, :, None, :], kk, vv, attn_mask=mask)
            x = x + blk.proj(y.reshape(x.shape[0], -1))
            x = x + blk.mlp(x)
        buf["logits"] = m.logits(x)

    def _capture(self, size: int) -> None:
        buf = self.bufs[size]
        # warm up on a side stream first: lazy init (cuBLAS handles, allocator) can't be captured
        side = torch.cuda.Stream(device=self.device)
        side.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(side):
            for _ in range(2):
                self._forward(buf)
        torch.cuda.current_stream(self.device).wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self._pool):
            self._forward(buf)  # buf["logits"] now points at the graph's output memory
        self._pool = graph.pool()
        self.graphs[size] = graph

    def _buffers(self, size: int) -> dict[str, torch.Tensor]:
        if size not in self.bufs:
            self.bufs[size] = self._alloc(size)
            if self.use_graphs:
                self._capture(size)
        return self.bufs[size]

    def capture_all(self) -> None:
        """Make every bucket up front, largest first so smaller graphs reuse its memory pool.
        Capturing runs the step on padding only; nothing touches a real sequence's cache rows."""
        for size in reversed(self.batch_sizes):
            self._buffers(size)

    def run(self, seqs: list[Sequence]) -> torch.Tensor:
        """Logits [len(seqs), vocab] for one decode step, same contract as ModelRunner.decode."""
        if not self.can_run(seqs):
            raise ValueError(f"batch of {len(seqs)} (longest {max(s.num_tokens for s in seqs)} "
                             f"tokens) doesn't fit buckets up to {self.max_batch_size} rows x "
                             f"{self.max_model_len} tokens" if seqs else "empty decode batch")
        b, pad, t = len(seqs), self.cache.pad_slot, self.max_model_len
        size = self.bucket(b)
        buf = self._buffers(size)
        # built host-side, then copied into the static buffers in place: one transfer each
        lens = [s.num_tokens for s in seqs]
        tokens = [s.tokens[-1] for s in seqs] + [0] * (size - b)
        pos = [n - 1 for n in lens] + [0] * (size - b)
        slots = [self.cache.slot_list(s, n - 1, n)[0] for s, n in zip(seqs, lens, strict=True)]
        rows = [self.cache.slot_list(s, 0, n) + [pad] * (t - n)
                for s, n in zip(seqs, lens, strict=True)]
        rows += [[pad] * t] * (size - b)
        buf["tokens"].copy_(torch.tensor(tokens), non_blocking=True)
        buf["pos"].copy_(torch.tensor(pos), non_blocking=True)
        buf["slots"].copy_(torch.tensor(slots + [pad] * (size - b)), non_blocking=True)
        buf["gather"].copy_(torch.tensor(rows), non_blocking=True)
        if self.use_graphs:
            self.graphs[size].replay()
        else:
            self._forward(buf)
        self.num_steps += 1
        # the graph overwrites its output on the next replay, so hand back a copy
        return buf["logits"][:b].clone()
