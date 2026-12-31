"""Paged KV cache bookkeeping.

GPU KV memory is carved into fixed-size blocks of `block_size` token slots. Each sequence
owns a block table (logical block i -> physical block id), so memory is allocated as a
sequence grows instead of reserving max_len up front. That's the core idea behind
PagedAttention: almost no fragmentation, so many more sequences fit in a batch.

Prefix caching (opt-in, `enable_prefix_caching=True`): every *full* block is identified by a
chained hash of (hash of the previous block, the tokens in this block), so a hash names the
whole prefix up to and including that block, not just its 16 tokens. When a new sequence's
leading blocks hash to blocks already in the cache, it points its block table at those
physical blocks instead of allocating and recomputing them, and each physical block keeps a
reference count. A block whose count drops to zero keeps its K/V and stays findable by hash
until memory is needed; then the least recently freed one is evicted (LRU).

Shared blocks are never written to: only full blocks are shared, and decode only ever writes
into a sequence's last, partially filled block, which is always private. So no copy-on-write
is needed.
"""

from __future__ import annotations

from collections import OrderedDict, deque

from .sequence import Sequence


class OutOfBlocks(RuntimeError):
    pass


class BlockManager:
    def __init__(self, num_blocks: int, block_size: int = 16,
                 enable_prefix_caching: bool = False):
        if num_blocks <= 0 or block_size <= 0:
            raise ValueError("num_blocks and block_size must be positive")
        self.num_blocks, self.block_size = num_blocks, block_size
        self.enable_prefix_caching = enable_prefix_caching
        self._free: deque[int] = deque(range(num_blocks))  # free and holding nothing useful
        self.tables: dict[int, list[int]] = {}
        # prefix-cache state (stays empty when caching is off)
        self._ref = [0] * num_blocks
        self._hash_to_block: dict[int, int] = {}
        self._block_hash: dict[int, int] = {}
        self._evictable: OrderedDict[int, None] = OrderedDict()  # ref 0 but cached, LRU first
        self._cached_tokens: dict[int, int] = {}
        self.prefix_query_tokens = 0  # prompt tokens seen by allocate()
        self.prefix_hit_tokens = 0  # of those, how many were served from the cache

    # -- queries -------------------------------------------------------------
    @property
    def num_free(self) -> int:
        """Blocks that can be handed out right now (including evictable cached blocks)."""
        return len(self._free) + len(self._evictable)

    def blocks_needed(self, num_tokens: int) -> int:
        return -(-num_tokens // self.block_size)  # ceil

    def block_hashes(self, tokens: list[int]) -> list[int]:
        """Chained hashes of every full block of `tokens` (a trailing partial block is skipped)."""
        out, prev, bs = [], None, self.block_size
        for i in range(len(tokens) // bs):
            prev = hash((prev, tuple(tokens[i * bs:(i + 1) * bs])))
            out.append(prev)
        return out

    def _lookup(self, seq: Sequence) -> list[int]:
        """Physical blocks holding the longest cached prefix of `seq`.

        At least one token is always left uncached, because prefill must run the last token
        to get logits for the next one.
        """
        if not self.enable_prefix_caching:
            return []
        hits = []
        for h in self.block_hashes(seq.tokens):
            b = self._hash_to_block.get(h)
            if b is None:
                break
            hits.append(b)
        if hits and len(hits) * self.block_size >= seq.num_tokens:
            hits.pop()
        return hits

    def _free_blocks_needed(self, seq: Sequence) -> int:
        hits = self._lookup(seq)
        # reusing an evictable hit also takes it out of the free pool
        revived = sum(1 for b in hits if self._ref[b] == 0)
        return self.blocks_needed(seq.num_tokens) - len(hits) + revived

    def can_allocate(self, seq: Sequence) -> bool:
        return self._free_blocks_needed(seq) <= self.num_free

    def num_cached_tokens(self, seq: Sequence) -> int:
        """How many leading tokens of `seq` already had K/V in the cache at allocation."""
        return self._cached_tokens.get(seq.id, 0)

    def uncached_tokens(self, seq: Sequence) -> int:
        """Prefill tokens `seq` would actually compute if allocated now."""
        return seq.num_tokens - len(self._lookup(seq)) * self.block_size

    def needs_new_block(self, seq: Sequence) -> bool:
        """True if the sequence's tokens no longer fit in the blocks it owns.

        Decode writes K/V for the newest token (position num_tokens - 1), so the table must
        cover num_tokens positions. (An earlier version checked `num_tokens % block_size == 0`,
        which skipped the token sampled right after prefill; the real model runner caught it.)
        """
        return self.blocks_needed(seq.num_tokens) > len(self.tables[seq.id])

    def can_append(self, seq: Sequence) -> bool:
        return not self.needs_new_block(seq) or self.num_free > 0

    def can_reserve(self, seq: Sequence, num_tokens: int) -> bool:
        """True if `reserve(seq, num_tokens)` would succeed right now."""
        return self.blocks_needed(num_tokens) - len(self.tables[seq.id]) <= self.num_free

    def slot(self, seq: Sequence, pos: int) -> int:
        """Physical slot index for token position `pos` (what the attention kernel reads)."""
        block = self.tables[seq.id][pos // self.block_size]
        return block * self.block_size + pos % self.block_size

    def ref_count(self, block: int) -> int:
        return self._ref[block]

    # -- mutations -----------------------------------------------------------
    def _take_free(self) -> int:
        if self._free:
            b = self._free.popleft()
        else:  # evict the least recently freed cached block
            b, _ = self._evictable.popitem(last=False)
            del self._hash_to_block[self._block_hash.pop(b)]
        self._ref[b] = 1
        return b

    def allocate(self, seq: Sequence, register_upto: int | None = None) -> None:
        """Give `seq` a block table covering all its tokens, reusing cached prefix blocks.

        With prefix caching, the full blocks inside the first `register_upto` tokens (default:
        all of them) become findable by hash right away. Chunked prefill passes only the tokens
        its first chunk computes and registers the rest with `register_prefix` as later chunks
        are scheduled, so no other sequence can hit a block whose K/V hasn't been written yet.
        """
        if seq.id in self.tables:
            raise ValueError(f"seq {seq.id} already allocated")
        hits = self._lookup(seq)
        need = self._free_blocks_needed(seq)
        if need > self.num_free:
            raise OutOfBlocks(f"need {need} blocks, {self.num_free} free")
        for b in hits:
            if self._ref[b] == 0:
                del self._evictable[b]
            self._ref[b] += 1
        table = hits + [self._take_free()
                        for _ in range(self.blocks_needed(seq.num_tokens) - len(hits))]
        self.tables[seq.id] = table
        if self.enable_prefix_caching:
            self._cached_tokens[seq.id] = len(hits) * self.block_size
            self.prefix_query_tokens += seq.num_tokens
            self.prefix_hit_tokens += len(hits) * self.block_size
            self.register_prefix(seq, seq.num_tokens if register_upto is None else register_upto)

    def register_prefix(self, seq: Sequence, upto: int) -> None:
        """Make the full blocks inside `seq`'s first `upto` tokens findable by hash.

        Call this once the prefill that fills them is scheduled: prefill runs in batch order,
        before any later sequence reads them, so they're safe to share right away.
        """
        if not self.enable_prefix_caching:
            return
        table = self.tables[seq.id]
        for i, h in enumerate(self.block_hashes(seq.tokens[:upto])):
            if h not in self._hash_to_block and table[i] not in self._block_hash:
                self._hash_to_block[h] = table[i]
                self._block_hash[table[i]] = h

    def append_slot(self, seq: Sequence) -> None:
        """Reserve room for one more token; grabs a block only on a block boundary."""
        if self.needs_new_block(seq):
            if not self.num_free:
                raise OutOfBlocks(f"seq {seq.id} needs a block, none free")
            self.tables[seq.id].append(self._take_free())

    def reserve(self, seq: Sequence, num_tokens: int) -> None:
        """Grow `seq`'s table to cover positions 0..num_tokens-1, ahead of its real length.

        Speculative decoding writes K/V for draft tokens that may be rejected, so it needs
        slots past `seq.num_tokens`. All-or-nothing: on OutOfBlocks the table is unchanged.
        """
        need = self.blocks_needed(num_tokens) - len(self.tables[seq.id])
        if need > self.num_free:
            raise OutOfBlocks(f"seq {seq.id} needs {need} blocks, {self.num_free} free")
        for _ in range(need):
            self.tables[seq.id].append(self._take_free())

    def free(self, seq: Sequence) -> None:
        self._cached_tokens.pop(seq.id, None)
        table = self.tables.pop(seq.id, [])
        # With caching, release tail-first so a sequence's last blocks are evicted before its
        # (more likely shared) prefix. Without it, keep plain FIFO order.
        for b in reversed(table) if self.enable_prefix_caching else table:
            self._ref[b] -= 1
            if self._ref[b] > 0:
                continue
            if b in self._block_hash:
                self._evictable[b] = None
            else:
                self._free.append(b)

    def utilization(self) -> float:
        return 1 - self.num_free / self.num_blocks

    @property
    def prefix_hit_rate(self) -> float:
        return self.prefix_hit_tokens / self.prefix_query_tokens if self.prefix_query_tokens else 0.0
