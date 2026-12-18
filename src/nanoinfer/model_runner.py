"""Serve a real GPT through the paged KV cache, driven by the same Scheduler + BlockManager.

KV memory is one tensor per layer of shape [num_blocks * block_size, n_kv_head, head_dim]. A
sequence's tokens live wherever its block table points, so attention has to *gather* K/V
through the block table: that's paged attention (a PyTorch reference version; a fused
kernel is next on the roadmap).

Slot invariant (matches the scheduler's accounting): before every step, a sequence owns
slots for positions 0..num_tokens-1. Prefill writes K/V for every token it is given; decode
feeds the last token (position num_tokens-1), writes its K/V, and attends over 0..pos.

The runner works with any model that has the pieces `GPT` (model.py) and `Qwen2` (qwen2.py) share:
`embed(ids, pos) -> (x, rope)`, blocks with `attn_inputs(x, rope) -> q, k, v`, `proj` and `mlp`,
and `logits(x)`. K/V are cached per K/V head and expanded to the query heads only to attend.

With chunked prefill a step can mix decodes and prefill chunks. Here they run as separate
calls inside one engine step (a fused engine would pack them into one varlen kernel launch);
what matters for latency is that decodes are no longer skipped while a long prompt prefills.
"""

from __future__ import annotations

import time
from collections.abc import Iterable
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from .block_manager import BlockManager
from .model import GPT, expand_kv
from .qwen2 import Qwen2
from .scheduler import Batch, Scheduler
from .sequence import Sequence

Model = GPT | Qwen2


class PagedKVCache:
    def __init__(self, model: Model, bm: BlockManager):
        c = model.cfg
        shape = (bm.num_blocks * bm.block_size, c.n_kv_head, c.head_dim)
        dtype = model.wte.weight.dtype
        self.k = [torch.zeros(shape, dtype=dtype) for _ in range(c.n_layer)]
        self.v = [torch.zeros(shape, dtype=dtype) for _ in range(c.n_layer)]
        self.bm = bm

    def slots(self, seq: Sequence, start: int, end: int) -> torch.Tensor:
        table, bs = self.bm.tables[seq.id], self.bm.block_size
        return torch.tensor([table[p // bs] * bs + p % bs for p in range(start, end)])


class ModelRunner:
    def __init__(self, model: Model, cache: PagedKVCache, temperature: float = 0.0,
                 top_k: int | None = None, seed: int = 0):
        self.model, self.cache = model, cache
        self.temperature, self.top_k = temperature, top_k
        self.gen = torch.Generator().manual_seed(seed)

    @torch.no_grad()
    def prefill(self, seq: Sequence, start: int | None = None,
                end: int | None = None) -> torch.Tensor:
        """Run tokens start..end-1 of `seq`; returns the logits after token end-1.

        Positions 0..start-1 must already have K/V in the cache: shared prefix-cache blocks,
        or earlier chunks of a chunked prefill. The new tokens' queries attend over that K/V,
        gathered through the block table, plus their own (causally). Defaults: start = the
        prefix-cache hit length, end = every token (prompt + anything generated before a
        preemption).
        """
        m = self.model
        if start is None:
            start = self.cache.bm.num_cached_tokens(seq)
        n = seq.num_tokens if end is None else end
        if not 0 <= start < n <= seq.num_tokens:
            raise ValueError(f"bad prefill range [{start}, {n}) for {seq.num_tokens} tokens")
        x, rope = m.embed(torch.tensor(seq.tokens[start:n]), torch.arange(start, n))
        new_slots = self.cache.slots(seq, start, n)
        all_slots = self.cache.slots(seq, 0, n) if start else new_slots
        # query i sits at position start+i and may see key positions 0..start+i
        mask = (torch.arange(n)[None, :] <= torch.arange(start, n)[:, None]) if start else None
        for li, blk in enumerate(m.blocks):
            q, k, v = blk.attn_inputs(x, rope)
            self.cache.k[li][new_slots], self.cache.v[li][new_slots] = k, v
            if start:
                k, v = self.cache.k[li][all_slots], self.cache.v[li][all_slots]
            k, v = expand_kv(k, m.cfg), expand_kv(v, m.cfg)
            y = F.scaled_dot_product_attention(q.transpose(0, 1), k.transpose(0, 1),
                                               v.transpose(0, 1), attn_mask=mask,
                                               is_causal=mask is None)
            x = x + blk.proj(y.transpose(0, 1).reshape(n - start, -1))
            x = x + blk.mlp(x)
        return m.logits(x[-1])

    @torch.no_grad()
    def decode(self, seqs: list[Sequence]) -> torch.Tensor:
        """One token for each sequence, batched, attending over K/V gathered via block tables."""
        m = self.model
        b = len(seqs)
        pos = torch.tensor([s.num_tokens - 1 for s in seqs])
        x, rope = m.embed(torch.tensor([s.tokens[-1] for s in seqs]), pos)
        new_slots = torch.cat([self.cache.slots(s, s.num_tokens - 1, s.num_tokens) for s in seqs])
        lens = pos + 1
        t = int(lens.max())
        gather = torch.zeros(b, t, dtype=torch.long)
        for i, s in enumerate(seqs):
            gather[i, : lens[i]] = self.cache.slots(s, 0, int(lens[i]))
        mask = torch.arange(t)[None, :] < lens[:, None]  # [b, t]
        for li, blk in enumerate(m.blocks):
            q, k, v = blk.attn_inputs(x, rope)  # [b, h, d]
            self.cache.k[li][new_slots], self.cache.v[li][new_slots] = k, v
            kk = expand_kv(self.cache.k[li][gather], m.cfg).transpose(1, 2)  # [b, h, t, d]
            vv = expand_kv(self.cache.v[li][gather], m.cfg).transpose(1, 2)
            y = F.scaled_dot_product_attention(q[:, :, None, :], kk, vv,
                                               attn_mask=mask[:, None, None, :])
            x = x + blk.proj(y.reshape(b, -1))
            x = x + blk.mlp(x)
        return m.logits(x)

    def sample(self, logits: torch.Tensor) -> list[int]:
        if logits.dim() == 1:
            logits = logits[None]
        if self.temperature <= 0:
            return logits.argmax(-1).tolist()
        logits = logits / self.temperature
        if self.top_k:
            kth = torch.topk(logits, self.top_k, dim=-1).values[:, -1:]
            logits = logits.masked_fill(logits < kth, float("-inf"))
        return torch.multinomial(F.softmax(logits, -1), 1, generator=self.gen).squeeze(1).tolist()

    def step(self, batch: Batch) -> list[int]:
        """Run one scheduler step; returns one token per sequence in `batch.seqs` (same order)."""
        out = self.sample(self.decode(batch.decode)) if batch.decode else []
        for seq, chunk in zip(batch.prefill, batch.chunks, strict=True):
            logits = self.prefill(seq, chunk.start, chunk.end)
            if chunk.final:  # a partial chunk only fills the cache; nothing to sample yet
                out += self.sample(logits)
        return out


@dataclass
class ServeStats:
    policy: str
    requests: int
    tokens: int
    seconds: float
    forward_passes: int
    preemptions: int = 0
    outputs: dict = field(default_factory=dict, repr=False)
    prefill_tokens: int = 0  # tokens actually run through prefill
    prefix_hit_rate: float = 0.0
    ttft: list = field(default_factory=list, repr=False)  # s from start to each first token
    itl: list = field(default_factory=list, repr=False)  # s between a request's tokens
    decode_stalls: int = 0  # times a request mid-generation got a step with no token for it
    finish_reasons: dict = field(default_factory=dict, repr=False)  # "stop" or "length", by request

    @property
    def tok_per_s(self) -> float:
        return self.tokens / self.seconds


def serve_continuous(model: Model, requests: list[tuple[list[int], int]], max_num_seqs: int = 32,
                     num_blocks: int = 512, block_size: int = 16,
                     enable_prefix_caching: bool = False, enable_chunked_prefill: bool = False,
                     max_num_batched_tokens: int = 512, stop_tokens: Iterable[int] = (),
                     **sampling) -> ServeStats:
    """Serve `requests` (all arriving at t=0) with continuous batching on the paged KV cache.

    Records when every token comes out, so latency (time to first token, inter-token
    latency) can be compared across policies, not just throughput.

    Each request's length is a limit: sampling any of `stop_tokens` ends it sooner, and its batch
    slot and KV blocks are free for the next step. The scheduler can't know this in advance, so
    admission still checks that the full length would fit.
    """
    stop = frozenset(stop_tokens)
    bm = BlockManager(num_blocks, block_size, enable_prefix_caching=enable_prefix_caching)
    sched = Scheduler(bm, max_num_seqs=max_num_seqs, max_prefill_tokens=4096,
                      enable_chunked_prefill=enable_chunked_prefill,
                      max_num_batched_tokens=max_num_batched_tokens)
    runner = ModelRunner(model, PagedKVCache(model, bm), **sampling)
    seqs = []
    for prompt, n in requests:
        seq = Sequence(prompt=list(prompt), max_new_tokens=n, stop_tokens=stop)
        sched.add(seq)
        seqs.append(seq)
    emitted: dict[int, list[float]] = {s.id: [] for s in seqs}
    t0, passes = time.perf_counter(), 0
    stalls = 0
    while sched.has_work:
        decoding = [s for s in sched.running if not sched.is_prefilling(s)]
        batch = sched.schedule()
        if batch.empty:
            raise RuntimeError("scheduler stalled")
        stalls += sum(s not in batch.decode for s in decoding)
        emitting = batch.seqs
        sched.update(batch, runner.step(batch))
        now = time.perf_counter() - t0
        for s in emitting:  # each emits exactly one new token per step
            emitted[s.id].append(now)
        passes += 1
    ttft = [emitted[s.id][0] for s in seqs]
    itl = [b - a for s in seqs for a, b in zip(emitted[s.id], emitted[s.id][1:])]
    return ServeStats("continuous batching (paged KV)", len(requests),
                      sum(len(s.output) for s in seqs), time.perf_counter() - t0, passes,
                      sched.num_preemptions, {i: s.output for i, s in enumerate(seqs)},
                      sched.num_prefill_tokens, bm.prefix_hit_rate, ttft, itl, stalls,
                      {i: s.finish_reason for i, s in enumerate(seqs)})


def serve_static(model: Model, requests: list[tuple[list[int], int]], batch_size: int = 32,
                 block_size: int = 16, stop_tokens: Iterable[int] = (),
                 **sampling) -> ServeStats:
    """HF-generate-style static batching: a group runs until its longest request finishes,
    and finished rows keep occupying (and computing in) the batch."""
    stop = frozenset(stop_tokens)
    max_tokens = max(len(p) + n for p, n in requests)
    bm = BlockManager(batch_size * -(-max_tokens // block_size) + batch_size, block_size)
    runner = ModelRunner(model, PagedKVCache(model, bm), **sampling)
    outputs, reasons, tokens, passes = {}, {}, 0, 0
    t0 = time.perf_counter()
    for g in range(0, len(requests), batch_size):
        group = [Sequence(prompt=list(p), max_new_tokens=n, stop_tokens=stop)
                 for p, n in requests[g: g + batch_size]]
        for s in group:
            bm.allocate(s)
        for s in group:
            s.append(runner.sample(runner.prefill(s))[0])
        passes += 1
        while not all(s.done for s in group):
            for s in group:
                bm.append_slot(s)
            # finished rows stay in the batch as padding: computed, then thrown away
            nxt = runner.sample(runner.decode(group))
            for s, tok in zip(group, nxt, strict=True):
                if not s.done:
                    s.append(tok)
            passes += 1
        for j, s in enumerate(group):
            outputs[g + j], reasons[g + j] = s.output, s.finish_reason
            tokens += len(s.output)
            bm.free(s)
    return ServeStats("static batching", len(requests), tokens, time.perf_counter() - t0,
                      passes, 0, outputs, finish_reasons=reasons)


@torch.no_grad()
def generate_naive(model: Model, prompt: list[int], n: int,
                   stop_tokens: Iterable[int] = ()) -> list[int]:
    """Greedy reference: recompute the whole sequence every token, no cache at all."""
    ids, stop = list(prompt), frozenset(stop_tokens)
    for _ in range(n):
        logits, _ = model(torch.tensor([ids]))
        ids.append(int(logits[0, -1].argmax()))
        if ids[-1] in stop:
            break
    return ids[len(prompt):]
