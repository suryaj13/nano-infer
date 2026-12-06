"""Continuous batching scheduler.

Every step it either admits waiting prompts (prefill) or advances every running sequence by
one token (decode). Finished sequences leave immediately, freeing blocks for the next request.
If decode runs out of KV blocks, the newest running sequence is preempted: its blocks are freed
and it goes back to the front of the queue to be recomputed later.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from .block_manager import BlockManager
from .sequence import Sequence, Status


@dataclass
class Batch:
    prefill: list[Sequence] = field(default_factory=list)
    decode: list[Sequence] = field(default_factory=list)
    preempted: list[Sequence] = field(default_factory=list)

    @property
    def seqs(self) -> list[Sequence]:
        return self.prefill or self.decode

    @property
    def num_tokens(self) -> int:
        return sum(s.num_tokens for s in self.prefill) + len(self.decode)


class Scheduler:
    def __init__(self, blocks: BlockManager, max_num_seqs: int = 64,
                 max_prefill_tokens: int = 4096):
        self.blocks = blocks
        self.max_num_seqs, self.max_prefill_tokens = max_num_seqs, max_prefill_tokens
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []
        self.num_preemptions = 0
        self.num_prefill_tokens = 0  # tokens actually run through prefill (cache hits excluded)

    def add(self, seq: Sequence) -> None:
        if self.blocks.blocks_needed(seq.num_tokens + seq.max_new_tokens) > self.blocks.num_blocks:
            raise ValueError(f"seq {seq.id} can never fit in the KV cache")
        self.waiting.append(seq)

    @property
    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    def schedule(self) -> Batch:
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
        if batch.prefill:
            self.running.extend(batch.prefill)
            return batch

        # 2) otherwise decode every running sequence, preempting newest-first if out of blocks
        for seq in list(self.running):
            if seq not in self.running:  # preempted earlier in this loop
                continue
            while not self.blocks.can_append(seq):
                victim = self.running[-1]
                self._preempt(victim)
                batch.preempted.append(victim)
                if victim is seq:
                    break
            if seq in self.running:
                self.blocks.append_slot(seq)
                batch.decode.append(seq)
        return batch

    def _preempt(self, seq: Sequence) -> None:
        self.running.remove(seq)
        self.blocks.free(seq)
        seq.status = Status.WAITING
        self.waiting.appendleft(seq)  # recompute: prompt + generated so far are re-prefilled
        self.num_preemptions += 1

    def update(self, batch: Batch, next_tokens: list[int]) -> list[Sequence]:
        """Feed one sampled token per sequence in `batch.seqs`; returns sequences that finished."""
        finished = []
        for seq, tok in zip(batch.seqs, next_tokens, strict=True):
            seq.append(tok)
            if seq.done:
                self.running.remove(seq)
                self.blocks.free(seq)
                finished.append(seq)
        return finished
