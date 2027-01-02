"""Serve a real GPT through the paged KV cache, driven by the same Scheduler + BlockManager.

KV memory is one tensor per layer of shape [num_blocks * block_size, n_kv_head, head_dim]. A
sequence's tokens live wherever its block table points, so attention has to read K/V
through the block table: that's paged attention. By default decode gathers K/V into a padded
tensor and runs SDPA; `attn_backend="triton"` uses the fused kernel in `paged_attention.py`
instead, which reads K/V block by block straight from the cache.

Slot invariant (matches the scheduler's accounting): before every step, a sequence owns
slots for positions 0..num_tokens-1. Prefill writes K/V for every token it is given; decode
feeds the last token (position num_tokens-1), writes its K/V, and attends over 0..pos.

Everything the runner makes (the cache, slot and position indices, masks) goes on the model's
device, so moving the model with `.to("cuda")` or loading it there (`load_qwen2(..., device=)`)
moves the whole engine. Block tables stay host-side Python, as the scheduler owns them; their
slot indices are copied to the device once per call.

The runner works with any model that has the pieces `GPT` (model.py) and `Qwen2` (qwen2.py) share:
`embed(ids, pos) -> (x, rope)`, blocks with `attn_inputs(x, rope) -> q, k, v`, `proj` and `mlp`,
and `logits(x)`. K/V are cached per K/V head and expanded to the query heads only to attend.

With chunked prefill a step can mix decodes and prefill chunks. Here they run as separate
calls inside one engine step (a fused engine would pack them into one varlen kernel launch);
what matters for latency is that decodes are no longer skipped while a long prompt prefills.

Decode can also run through fixed-shape buffers (`DecodeGraphs`, cuda_graph.py) so a GPU can
capture it as a CUDA graph; batches it can't hold fall back to the eager `decode` here.
"""

from __future__ import annotations

import time
from collections.abc import Iterable
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from .block_manager import BlockManager
from .cuda_graph import DecodeGraphs, default_batch_sizes
from .model import GPT, expand_kv, gather_rows
from .paged_attention import BACKENDS, paged_attention
from .qwen2 import Qwen2
from .sampling import SamplingParams, sample_rows
from .scheduler import Batch, Scheduler
from .sequence import Sequence

Model = GPT | Qwen2


KV_DTYPES = (None, "int8")


def quantize_int8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric int8 per (token, head): x [..., head_dim] -> (q int8, scale [..., 1]).

    Each head vector gets its own scale, absmax / 127, so an outlier in one token or head
    doesn't cost precision anywhere else. Rounding error is at most scale / 2 per element;
    an all-zero vector comes back exactly.
    """
    scale = x.abs().amax(dim=-1, keepdim=True).float() / 127.0
    scale = scale.clamp_min(torch.finfo(torch.float32).tiny)
    q = torch.round(x.float() / scale).clamp_(-127, 127).to(torch.int8)
    return q, scale.to(x.dtype)


def dequantize_int8(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return q.to(scale.dtype) * scale


class PagedKVCache:
    """K/V for every block, one tensor per layer.

    `pad_slot=True` adds one row past the last block that no sequence ever owns: fixed-shape
    decode (`DecodeGraphs`) points its padding rows there, for writes and for masked reads.

    `kv_dtype="int8"` stores K and V as int8 with one scale per (token, head) in the model's
    dtype: for head_dim 64 a head vector takes 64 bytes plus its scale (68 in all for an fp32
    model, 66 for bf16) instead of 256 (fp32) or 128 (bf16), so the same memory holds about
    3.8x or 1.9x the tokens. Values are
    quantized when written and dequantized when gathered; attention always runs in the model's
    dtype. Every path (prefill, decode, extend, fixed-shape decode) attends over exactly what
    is stored, so a chunked or preempted request sees the same K/V as an unchunked one.

    Go through `write` and `gather`; `k`/`v` (and `k_scale`/`v_scale`) are the raw storage.
    """

    def __init__(self, model: Model, bm: BlockManager, pad_slot: bool = False,
                 kv_dtype: str | None = None):
        if kv_dtype not in KV_DTYPES:
            raise ValueError(f"kv_dtype must be one of {KV_DTYPES}, got {kv_dtype!r}")
        c = model.cfg
        rows = bm.num_blocks * bm.block_size
        self.pad_slot = rows if pad_slot else None
        shape = (rows + int(pad_slot), c.n_kv_head, c.head_dim)
        w = model.wte.weight
        self.device, self.dtype, self.kv_dtype = w.device, w.dtype, kv_dtype
        store = torch.int8 if kv_dtype == "int8" else w.dtype
        self.k = [torch.zeros(shape, dtype=store, device=w.device) for _ in range(c.n_layer)]
        self.v = [torch.zeros(shape, dtype=store, device=w.device) for _ in range(c.n_layer)]
        self.k_scale = self.v_scale = None
        if kv_dtype == "int8":
            sshape = (*shape[:-1], 1)
            self.k_scale = [torch.zeros(sshape, dtype=w.dtype, device=w.device)
                            for _ in range(c.n_layer)]
            self.v_scale = [torch.zeros(sshape, dtype=w.dtype, device=w.device)
                            for _ in range(c.n_layer)]
        self.bm = bm

    @property
    def bytes_per_token(self) -> int:
        """KV bytes one token takes across all layers, scales included."""
        tensors = [self.k, self.v] + ([self.k_scale, self.v_scale] if self.k_scale else [])
        return sum(t[0][0].numel() * t[0].element_size() for t in tensors) * len(self.k)

    def write(self, li: int, slots: torch.Tensor, k: torch.Tensor,
              v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Store k, v [..., n_kv_head, head_dim] at `slots` of layer `li`; returns them as stored.

        In place (an index_put on fixed buffers), so it can be captured in a CUDA graph.
        """
        if self.kv_dtype is None:
            self.k[li][slots], self.v[li][slots] = k, v
            return k, v
        (qk, sk), (qv, sv) = quantize_int8(k), quantize_int8(v)
        self.k[li][slots], self.k_scale[li][slots] = qk, sk
        self.v[li][slots], self.v_scale[li][slots] = qv, sv
        return dequantize_int8(qk, sk), dequantize_int8(qv, sv)

    def gather(self, li: int, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """K and V of layer `li` at cache rows `idx` (any shape), in the model's dtype."""
        k, v = gather_rows(self.k[li], idx), gather_rows(self.v[li], idx)
        if self.kv_dtype is None:
            return k, v
        return (dequantize_int8(k, gather_rows(self.k_scale[li], idx)),
                dequantize_int8(v, gather_rows(self.v_scale[li], idx)))

    def slots(self, seq: Sequence, start: int, end: int) -> torch.Tensor:
        return torch.tensor(self.slot_list(seq, start, end), device=self.device)

    def slot_list(self, seq: Sequence, start: int, end: int) -> list[int]:
        """Cache rows of positions start..end-1, as host-side ints."""
        table, bs = self.bm.tables[seq.id], self.bm.block_size
        return [table[p // bs] * bs + p % bs for p in range(start, end)]


class ModelRunner:
    def __init__(self, model: Model, cache: PagedKVCache, temperature: float = 0.0,
                 top_k: int | None = None, seed: int = 0,
                 decode_graphs: DecodeGraphs | None = None, attn_backend: str = "torch"):
        if attn_backend not in BACKENDS:
            raise ValueError(f"unknown attn_backend {attn_backend!r}; expected one of {BACKENDS}")
        if attn_backend != "torch" and decode_graphs is not None:
            # graph decode has its own fixed-shape gather (cuda_graph.py); not wired to the kernel
            raise ValueError("decode_graphs only supports attn_backend='torch' for now")
        if cache.device != model.wte.weight.device:
            raise ValueError(f"KV cache is on {cache.device} but the model is on "
                             f"{model.wte.weight.device}")
        if decode_graphs is not None and (decode_graphs.cache is not cache
                                          or decode_graphs.model is not model):
            raise ValueError("decode_graphs must be built on this runner's model and cache")
        self.model, self.cache = model, cache
        self.graphs, self.num_eager_decodes = decode_graphs, 0
        self.attn_backend = attn_backend
        self.device = cache.device
        self.temperature, self.top_k = temperature, top_k
        self.seed, self._gen = seed, None

    @property
    def gen(self) -> torch.Generator:
        """Sampling RNG, made on first use: multinomial needs one on the logits' device."""
        if self._gen is None:
            self._gen = torch.Generator(device=self.device).manual_seed(self.seed)
        return self._gen

    @torch.no_grad()
    def prefill(self, seq: Sequence, start: int | None = None,
                end: int | None = None, all_logits: bool = False) -> torch.Tensor:
        """Run tokens start..end-1 of `seq`; returns the logits after token end-1.

        With `all_logits=True` it returns logits after every token run, shape [end-start, vocab]
        (row i predicts the token at position start+i+1): speculative decoding verifies a whole
        run of draft tokens with one such call.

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
        dev = self.device
        pos = torch.arange(start, n, device=dev)
        x, rope = m.embed(torch.tensor(seq.tokens[start:n], device=dev), pos)
        new_slots = self.cache.slots(seq, start, n)
        all_slots = self.cache.slots(seq, 0, n) if start else new_slots
        # query i sits at position start+i and may see key positions 0..start+i
        mask = (torch.arange(n, device=dev)[None, :] <= pos[:, None]) if start else None
        for li, blk in enumerate(m.blocks):
            q, k, v = blk.attn_inputs(x, rope)
            k, v = self.cache.write(li, new_slots, k, v)
            if start:
                k, v = self.cache.gather(li, all_slots)
            k, v = expand_kv(k, m.cfg), expand_kv(v, m.cfg)
            y = F.scaled_dot_product_attention(q.transpose(0, 1), k.transpose(0, 1),
                                               v.transpose(0, 1), attn_mask=mask,
                                               is_causal=mask is None)
            x = x + blk.proj(y.transpose(0, 1).reshape(n - start, -1))
            x = x + blk.mlp(x)
        return m.logits(x) if all_logits else m.logits(x[-1])

    @torch.no_grad()
    def decode(self, seqs: list[Sequence]) -> torch.Tensor:
        """One token for each sequence, batched, attending over K/V read via block tables."""
        if self.attn_backend != "torch":
            return self._decode_paged(seqs)
        m = self.model
        dev, b = self.device, len(seqs)
        # lengths and gather indices are built host-side: reading them back from the device
        # would stall on every step
        lens = [s.num_tokens for s in seqs]
        t = max(lens)
        pos = torch.tensor([n - 1 for n in lens], device=dev)
        x, rope = m.embed(torch.tensor([s.tokens[-1] for s in seqs], device=dev), pos)
        new_slots = torch.tensor([self.cache.slot_list(s, n - 1, n)[0]
                                  for s, n in zip(seqs, lens, strict=True)], device=dev)
        rows = [self.cache.slot_list(s, 0, n) + [0] * (t - n) for s, n in zip(seqs, lens,
                                                                             strict=True)]
        gather = torch.tensor(rows, device=dev)
        mask = torch.arange(t, device=dev)[None, :] < (pos + 1)[:, None]  # [b, t]
        for li, blk in enumerate(m.blocks):
            q, k, v = blk.attn_inputs(x, rope)  # [b, h, d]
            self.cache.write(li, new_slots, k, v)
            kk, vv = self.cache.gather(li, gather)
            kk, vv = expand_kv(kk, m.cfg).transpose(1, 2), expand_kv(vv, m.cfg).transpose(1, 2)
            y = F.scaled_dot_product_attention(q[:, :, None, :], kk, vv,
                                               attn_mask=mask[:, None, None, :])
            x = x + blk.proj(y.reshape(b, -1))
            x = x + blk.mlp(x)
        return m.logits(x)

    @torch.no_grad()
    def _decode_paged(self, seqs: list[Sequence]) -> torch.Tensor:
        """`decode` through `paged_attention`: block tables go to the kernel as they are, and
        it reads each K/V row in place, so no gathered [b, t] copy and no expanded GQA heads."""
        m = self.model
        dev, b = self.device, len(seqs)
        lens = [s.num_tokens for s in seqs]
        tables = [self.cache.bm.tables[s.id] for s in seqs]
        width = max(map(len, tables))
        block_tables = torch.tensor([t + [0] * (width - len(t)) for t in tables], device=dev)
        context_lens = torch.tensor(lens, device=dev)
        pos = context_lens - 1
        x, rope = m.embed(torch.tensor([s.tokens[-1] for s in seqs], device=dev), pos)
        new_slots = torch.tensor([self.cache.slot_list(s, n - 1, n)[0]
                                  for s, n in zip(seqs, lens, strict=True)], device=dev)
        for li, blk in enumerate(m.blocks):
            q, k, v = blk.attn_inputs(x, rope)  # q [b, h, d]; k, v [b, kv_h, d]
            self.cache.k[li][new_slots], self.cache.v[li][new_slots] = k, v
            y = paged_attention(q, self.cache.k[li], self.cache.v[li], block_tables,
                                context_lens, self.cache.bm.block_size, backend=self.attn_backend)
            x = x + blk.proj(y.reshape(b, -1))
            x = x + blk.mlp(x)
        return m.logits(x)

    @torch.no_grad()
    def extend(self, seqs: list[Sequence], starts: list[int]) -> list[torch.Tensor]:
        """Run tokens starts[i]..num_tokens-1 of every `seqs[i]` in one batched pass.

        A ragged batch of short prefills: each sequence brings its own number of new tokens
        (at least one), positions below its start must already have K/V. Returns, per
        sequence, the logits after each of its new tokens ([n_i, vocab]; row j predicts
        position starts[i] + j + 1). Speculative serving verifies every sequence's guesses with
        one such call, and catches the draft up with another.

        New tokens are packed into one flat run (as a varlen kernel would take them) for the
        projections and MLP; only attention pads them out to [batch, longest run].
        """
        if len(seqs) != len(starts) or not seqs:
            raise ValueError("need one start per sequence, and at least one sequence")
        m, dev = self.model, self.device
        lens = [s.num_tokens for s in seqs]
        news = [n - st for n, st in zip(lens, starts, strict=True)]
        if any(not 0 <= st < n for st, n in zip(starts, lens, strict=True)):
            raise ValueError(f"bad extend starts {starts} for lengths {lens}")
        b, q_len, t = len(seqs), max(news), max(lens)
        ids = [tok for s, st in zip(seqs, starts, strict=True) for tok in s.tokens[st:]]
        pos_list = [p for st, n in zip(starts, lens, strict=True) for p in range(st, n)]
        pos = torch.tensor(pos_list, device=dev)
        x, rope = m.embed(torch.tensor(ids, device=dev), pos)
        new_slots = torch.tensor([sl for s, st, n in zip(seqs, starts, lens, strict=True)
                                  for sl in self.cache.slot_list(s, st, n)], device=dev)
        gather = torch.tensor([self.cache.slot_list(s, 0, n) + [0] * (t - n)
                               for s, n in zip(seqs, lens, strict=True)], device=dev)
        # flat token i sits at padded (row, col): row = its sequence, col = its offset there
        row = torch.tensor([i for i, k in enumerate(news) for _ in range(k)], device=dev)
        col = torch.tensor([j for k in news for j in range(k)], device=dev)
        qpos = torch.zeros(b, q_len, dtype=torch.long, device=dev)
        qpos[row, col] = pos
        # key p is visible to query (i, j) if p <= its position; padded queries see key 0 only
        # (any non-empty row avoids NaN; their outputs are dropped)
        mask = torch.arange(t, device=dev)[None, None, :] <= qpos[:, :, None]  # [b, q, t]
        for li, blk in enumerate(m.blocks):
            q, k, v = blk.attn_inputs(x, rope)  # [N, h, d]
            self.cache.write(li, new_slots, k, v)
            qq = q.new_zeros(b, q_len, *q.shape[1:])
            qq[row, col] = q
            kk, vv = self.cache.gather(li, gather)
            kk, vv = expand_kv(kk, m.cfg).transpose(1, 2), expand_kv(vv, m.cfg).transpose(1, 2)
            y = F.scaled_dot_product_attention(qq.transpose(1, 2), kk, vv,
                                               attn_mask=mask[:, None])  # [b, h, q, d]
            y = y.transpose(1, 2)[row, col]  # back to flat [N, h, d]
            x = x + blk.proj(y.reshape(len(ids), -1))
            x = x + blk.mlp(x)
        return list(m.logits(x).split(news))

    def sample(self, logits: torch.Tensor, seqs: list[Sequence] | None = None) -> list[int]:
        """One token per row. If any of `seqs` (one per row) carries its own `SamplingParams`,
        each row is sampled under its request's params (the runner's for the rest)."""
        if logits.dim() == 1:
            logits = logits[None]
        if seqs is not None and any(s.sampling is not None for s in seqs):
            default = SamplingParams(self.temperature, self.top_k)
            return sample_rows(logits, [s.sampling or default for s in seqs],
                               [s.gen for s in seqs], self.gen)
        if self.temperature <= 0:
            return logits.argmax(-1).tolist()
        logits = logits / self.temperature
        if self.top_k:
            kth = torch.topk(logits, self.top_k, dim=-1).values[:, -1:]
            logits = logits.masked_fill(logits < kth, float("-inf"))
        return torch.multinomial(F.softmax(logits, -1), 1, generator=self.gen).squeeze(1).tolist()

    def decode_step(self, seqs: list[Sequence]) -> torch.Tensor:
        """Decode through the fixed-shape graphs when the batch fits a bucket, else eagerly."""
        if self.graphs is not None and self.graphs.can_run(seqs):
            return self.graphs.run(seqs)
        self.num_eager_decodes += 1
        return self.decode(seqs)

    def step(self, batch: Batch) -> list[int]:
        """Run one scheduler step; returns one token per sequence in `batch.seqs` (same order)."""
        out = self.sample(self.decode_step(batch.decode), batch.decode) if batch.decode else []
        for seq, chunk in zip(batch.prefill, batch.chunks, strict=True):
            logits = self.prefill(seq, chunk.start, chunk.end)
            if chunk.final:  # a partial chunk only fills the cache; nothing to sample yet
                out += self.sample(logits, [seq])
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
    graph_decode_steps: int = 0  # decode steps run through a fixed-shape bucket (cuda_graphs=True)
    eager_decode_steps: int = 0  # decode steps run through the eager path

    @property
    def tok_per_s(self) -> float:
        return self.tokens / self.seconds


def serve_continuous(model: Model, requests: list[tuple[list[int], int]], max_num_seqs: int = 32,
                     num_blocks: int = 512, block_size: int = 16,
                     enable_prefix_caching: bool = False, enable_chunked_prefill: bool = False,
                     max_num_batched_tokens: int = 512, stop_tokens: Iterable[int] = (),
                     cuda_graphs: bool = False, max_model_len: int | None = None,
                     kv_dtype: str | None = None, **sampling) -> ServeStats:
    """Serve `requests` (all arriving at t=0) with continuous batching on the paged KV cache.

    Records when every token comes out, so latency (time to first token, inter-token
    latency) can be compared across policies, not just throughput.

    Each request's length is a limit: sampling any of `stop_tokens` ends it sooner, and its batch
    slot and KV blocks are free for the next step. The scheduler can't know this in advance, so
    admission still checks that the full length would fit.

    `cuda_graphs=True` decodes through `DecodeGraphs` with vLLM's batch buckets up to
    `max_num_seqs` and a context width of `max_model_len` (default: the longest request). On a GPU
    each bucket is captured as a CUDA graph; elsewhere the same fixed-shape path runs eagerly.

    `kv_dtype="int8"` stores the KV cache quantized (see `PagedKVCache`).
    """
    stop = frozenset(stop_tokens)
    bm = BlockManager(num_blocks, block_size, enable_prefix_caching=enable_prefix_caching)
    sched = Scheduler(bm, max_num_seqs=max_num_seqs, max_prefill_tokens=4096,
                      enable_chunked_prefill=enable_chunked_prefill,
                      max_num_batched_tokens=max_num_batched_tokens)
    cache = PagedKVCache(model, bm, pad_slot=cuda_graphs, kv_dtype=kv_dtype)
    graphs = None
    if cuda_graphs:
        graphs = DecodeGraphs(model, cache, max_model_len or max(len(p) + n for p, n in requests),
                              default_batch_sizes(max_num_seqs))
    runner = ModelRunner(model, cache, decode_graphs=graphs, **sampling)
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
                      {i: s.finish_reason for i, s in enumerate(seqs)},
                      graphs.num_steps if graphs else 0, runner.num_eager_decodes)


def serve_static(model: Model, requests: list[tuple[list[int], int]], batch_size: int = 32,
                 block_size: int = 16, stop_tokens: Iterable[int] = (),
                 kv_dtype: str | None = None, **sampling) -> ServeStats:
    """HF-generate-style static batching: a group runs until its longest request finishes,
    and finished rows keep occupying (and computing in) the batch."""
    stop = frozenset(stop_tokens)
    max_tokens = max(len(p) + n for p, n in requests)
    bm = BlockManager(batch_size * -(-max_tokens // block_size) + batch_size, block_size)
    runner = ModelRunner(model, PagedKVCache(model, bm, kv_dtype=kv_dtype), **sampling)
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
    dev = model.wte.weight.device
    for _ in range(n):
        logits, _ = model(torch.tensor([ids], device=dev))
        ids.append(int(logits[0, -1].argmax()))
        if ids[-1] in stop:
            break
    return ids[len(prompt):]
