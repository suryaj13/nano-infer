"""Continuous batching scheduler.

Default (prefill-first, like vLLM's original scheduler): every step either admits waiting
prompts (prefill) or advances every running sequence by one token (decode). Finished sequences
leave immediately, freeing blocks for the next request. If decode runs out of KV blocks, the
newest running sequence is preempted: its blocks are freed and it goes back to the front of the
queue to be recomputed later.

Chunked prefill (`enable_chunked_prefill=True`): the catch with prefill-first is that a step
which admits a long prompt does no decoding at all, so every running request's next token waits
for the whole prompt. With chunking, each step has a token budget (`max_num_batched_tokens`).
Running decodes are scheduled first (one token each), and whatever budget is left goes to
prefill, split into chunks: a prompt longer than the leftover budget is prefilled across
several steps, while decodes keep advancing every step. A sequence only samples a token when
its *final* chunk runs.

Lookahead slots (`num_lookahead_slots=k`, for speculative decoding): a decode step may write K/V
for up to `k` draft guesses past a sequence's last token, so each scheduled decode gets slots
for `num_tokens + k` positions (capped where its token budget ends) instead of `num_tokens`,
and preemption triggers when those can't be found. With chunked prefill each decode then
counts `1 + k` tokens against the step budget, since verifying it runs that many.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import NamedTuple

from .block_manager import BlockManager
from .sequence import Sequence, Status


class Chunk(NamedTuple):
    """Token positions [start, end) of a sequence that prefill computes this step."""

    start: int
    end: int
    final: bool  # end reaches the sequence's last token, so this chunk samples the next one


@dataclass
class Batch:
    prefill: list[Sequence] = field(default_factory=list)
    chunks: list[Chunk] = field(default_factory=list)  # parallel to `prefill`
    decode: list[Sequence] = field(default_factory=list)
    preempted: list[Sequence] = field(default_factory=list)

    @property
    def seqs(self) -> list[Sequence]:
        """Sequences that emit a token this step: every decode, then each final prefill chunk."""
        return self.decode + [s for s, c in zip(self.prefill, self.chunks) if c.final]

    @property
    def num_tokens(self) -> int:
        """Tokens run through the model this step (the thing the token budget limits)."""
        return sum(c.end - c.start for c in self.chunks) + len(self.decode)

    @property
    def empty(self) -> bool:
        return not (self.prefill or self.decode)


class Scheduler:
    def __init__(self, blocks: BlockManager, max_num_seqs: int = 64,
                 max_prefill_tokens: int = 4096, enable_chunked_prefill: bool = False,
                 max_num_batched_tokens: int = 512, num_lookahead_slots: int = 0):
        if num_lookahead_slots < 0:
            raise ValueError(f"num_lookahead_slots must be >= 0, got {num_lookahead_slots}")
        per_decode = 1 + num_lookahead_slots
        if enable_chunked_prefill and max_num_batched_tokens < max_num_seqs * per_decode:
            # otherwise a full batch of decodes alone could exceed the budget
            raise ValueError("max_num_batched_tokens must be >= max_num_seqs * "
                             "(1 + num_lookahead_slots)")
        self.num_lookahead_slots = num_lookahead_slots
        self.blocks = blocks
        self.max_num_seqs, self.max_prefill_tokens = max_num_seqs, max_prefill_tokens
        self.enable_chunked_prefill = enable_chunked_prefill
        self.max_num_batched_tokens = max_num_batched_tokens
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []
        self.num_preemptions = 0
        self.num_prefill_tokens = 0  # tokens actually run through prefill (cache hits excluded)
        self._prefilled: dict[int, int] = {}  # seq id -> tokens prefilled so far, mid-prefill only

    def add(self, seq: Sequence) -> None:
        if self.blocks.blocks_needed(seq.num_tokens + seq.max_new_tokens) > self.blocks.num_blocks:
            raise ValueError(f"seq {seq.id} can never fit in the KV cache")
        self.waiting.append(seq)

    @property
    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    def is_prefilling(self, seq: Sequence) -> bool:
        """True while `seq` is admitted but some of its prompt hasn't been prefilled yet."""
        return seq.id in self._prefilled

    def lookahead(self, seq: Sequence) -> int:
        """Draft guesses `seq` may take this step: `num_lookahead_slots`, but never so many
        that the guesses plus the target's own token would pass `max_new_tokens`."""
        return max(0, min(self.num_lookahead_slots, seq.max_new_tokens - len(seq.output) - 1))

    def _slots_wanted(self, seq: Sequence) -> int:
        return seq.num_tokens + self.lookahead(seq)

    def schedule(self) -> Batch:
        if self.enable_chunked_prefill:
            return self._schedule_chunked()
        batch = Batch()

        # 1) prefill as many waiting prompts as fit (prefill-first, like vLLM's default)
        budget = self.max_prefill_tokens
        while self.waiting and len(self.running) + len(batch.prefill) < self.max_num_seqs:
            seq = self.waiting[0]
            # with prefix caching, only the uncached suffix costs prefill compute
            cost = self.blocks.uncached_tokens(seq)
            if cost > budget or not self.blocks.can_allocate(seq):
                break
            self.waiting.popleft()
            self.blocks.allocate(seq)
            seq.status = Status.RUNNING
            budget -= cost
            self.num_prefill_tokens += cost
            batch.prefill.append(seq)
            batch.chunks.append(Chunk(seq.num_tokens - cost, seq.num_tokens, True))
        if batch.prefill:
            self.running.extend(batch.prefill)
            return batch

        # 2) otherwise decode every running sequence, preempting newest-first if out of blocks
        self._schedule_decodes(batch)
        return batch

    def _schedule_decodes(self, batch: Batch) -> None:
        """One token for every running sequence that has finished prefill (oldest first).

        If a sequence needs a new block and none is free, the newest running sequence is
        preempted (possibly the sequence itself, or one still mid-prefill).
        """
        for seq in list(self.running):
            if seq not in self.running or self.is_prefilling(seq):
                continue  # preempted earlier in this loop, or no token to decode yet
            want = self._slots_wanted(seq)
            while not self.blocks.can_reserve(seq, want):
                victim = self.running[-1]
                self._preempt(victim)
                batch.preempted.append(victim)
                if victim is seq:
                    break
            if seq in self.running:
                self.blocks.reserve(seq, want)
                batch.decode.append(seq)

    def _schedule_chunked(self) -> Batch:
        batch = Batch()
        # 1) decodes first: they are what a user is waiting on token by token
        self._schedule_decodes(batch)
        budget = self.max_num_batched_tokens - sum(1 + self.lookahead(s) for s in batch.decode)

        # 2) continue prompts already mid-prefill, oldest first
        for seq in self.running:
            if budget == 0:
                return batch
            if self.is_prefilling(seq):
                budget -= self._add_chunk(batch, seq, budget)

        # 3) admit new prompts while budget, batch slots and KV blocks allow
        while self.waiting and budget > 0 and len(self.running) < self.max_num_seqs:
            seq = self.waiting[0]
            if not self.blocks.can_allocate(seq):
                break
            self.waiting.popleft()
            # register nothing yet: _add_chunk shares blocks only as chunks that fill them run
            self.blocks.allocate(seq, register_upto=0)
            seq.status = Status.RUNNING
            self.running.append(seq)
            self._prefilled[seq.id] = self.blocks.num_cached_tokens(seq)
            budget -= self._add_chunk(batch, seq, budget)
        return batch

    def _add_chunk(self, batch: Batch, seq: Sequence, budget: int) -> int:
        """Schedule the next prefill chunk of `seq` (at most `budget` tokens); returns its size."""
        start = self._prefilled[seq.id]
        end = min(seq.num_tokens, start + budget)
        final = end == seq.num_tokens
        batch.prefill.append(seq)
        batch.chunks.append(Chunk(start, end, final))
        self.blocks.register_prefix(seq, end)
        self.num_prefill_tokens += end - start
        if final:
            del self._prefilled[seq.id]
        else:
            self._prefilled[seq.id] = end
        return end - start

    def _preempt(self, seq: Sequence) -> None:
        self.running.remove(seq)
        self.blocks.free(seq)
        self._prefilled.pop(seq.id, None)  # a preempted partial prefill restarts from scratch
        seq.status = Status.WAITING
        self.waiting.appendleft(seq)  # recompute: prompt + generated so far are re-prefilled
        self.num_preemptions += 1

    def abort(self, seq: Sequence) -> None:
        """Remove `seq` wherever it is (waiting, mid-prefill or decoding) and free its blocks.

        Only call this between steps, never with `seq` inside a batch still being run.
        """
        if seq in self.running:
            self.running.remove(seq)
            self.blocks.free(seq)
            self._prefilled.pop(seq.id, None)
        elif seq in self.waiting:
            self.waiting.remove(seq)
        else:
            raise ValueError(f"seq {seq.id} is not scheduled")
        seq.status = Status.FINISHED

    def update(self, batch: Batch, next_tokens: list[int]) -> list[Sequence]:
        """Feed one sampled token per sequence in `batch.seqs`; returns sequences that finished."""
        return self.update_multi(batch, [[t] for t in next_tokens])

    def update_multi(self, batch: Batch, new_tokens: list[list[int]]) -> list[Sequence]:
        """Feed a run of tokens per sequence in `batch.seqs` (speculative decoding emits 1..k+1).

        Tokens are appended in order until the sequence finishes; any left after a stop token
        or the length limit are dropped. Returns the sequences that finished.
        """
        finished = []
        for seq, toks in zip(batch.seqs, new_tokens, strict=True):
            if not toks:
                raise ValueError(f"seq {seq.id} got no token this step")
            for tok in toks:
                seq.append(tok)
                if seq.done:
                    break
            if seq.done:
                self.running.remove(seq)
                self.blocks.free(seq)
                finished.append(seq)
        return finished
