"""Paged KV cache bookkeeping.

GPU KV memory is carved into fixed-size blocks of `block_size` token slots. Each sequence
owns a block table (logical block i -> physical block id), so memory is allocated as a
sequence grows instead of reserving max_len up front. That's the core idea behind
PagedAttention: almost no fragmentation, so many more sequences fit in a batch.
"""

from __future__ import annotations

from collections import deque

from .sequence import Sequence


class OutOfBlocks(RuntimeError):
    pass


class BlockManager:
    def __init__(self, num_blocks: int, block_size: int = 16):
        if num_blocks <= 0 or block_size <= 0:
            raise ValueError("num_blocks and block_size must be positive")
        self.num_blocks, self.block_size = num_blocks, block_size
        self._free: deque[int] = deque(range(num_blocks))
        self.tables: dict[int, list[int]] = {}

    # -- queries -------------------------------------------------------------
    @property
    def num_free(self) -> int:
        return len(self._free)

    def blocks_needed(self, num_tokens: int) -> int:
        return -(-num_tokens // self.block_size)  # ceil

    def can_allocate(self, seq: Sequence) -> bool:
        return self.blocks_needed(seq.num_tokens) <= self.num_free

    def needs_new_block(self, seq: Sequence) -> bool:
        """True if the sequence's tokens no longer fit in the blocks it owns.

        Decode writes K/V for the newest token (position num_tokens - 1), so the table must
        cover num_tokens positions. (An earlier version checked `num_tokens % block_size == 0`,
        which skipped the token sampled right after prefill; the real model runner caught it.)
        """
        return self.blocks_needed(seq.num_tokens) > len(self.tables[seq.id])

    def can_append(self, seq: Sequence) -> bool:
        return not self.needs_new_block(seq) or self.num_free > 0

    def slot(self, seq: Sequence, pos: int) -> int:
        """Physical slot index for token position `pos` (what the attention kernel reads)."""
        block = self.tables[seq.id][pos // self.block_size]
        return block * self.block_size + pos % self.block_size

    # -- mutations -----------------------------------------------------------
    def allocate(self, seq: Sequence) -> None:
        if seq.id in self.tables:
            raise ValueError(f"seq {seq.id} already allocated")
        n = self.blocks_needed(seq.num_tokens)
        if n > self.num_free:
            raise OutOfBlocks(f"need {n} blocks, {self.num_free} free")
        self.tables[seq.id] = [self._free.popleft() for _ in range(n)]

    def append_slot(self, seq: Sequence) -> None:
        """Reserve room for one more token; grabs a block only on a block boundary."""
        if self.needs_new_block(seq):
            if not self._free:
                raise OutOfBlocks(f"seq {seq.id} needs a block, none free")
            self.tables[seq.id].append(self._free.popleft())

    def free(self, seq: Sequence) -> None:
        for b in self.tables.pop(seq.id, []):
            self._free.append(b)

    def utilization(self) -> float:
        return 1 - self.num_free / self.num_blocks
