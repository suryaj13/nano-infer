"""Speculative decoding on the paged KV cache, greedy or sampled.

A cheap draft model guesses the next `k` tokens one at a time; the target model then checks
all of them in a single forward pass (one `prefill` over the k guesses, with logits after
every position). The target keeps the longest run of guesses that match its own argmax, then
adds one token of its own: the correction at the first mismatch, or a bonus token if every
guess was right. So each target pass yields between 1 and k+1 tokens, and the output is
exactly what the target alone would produce greedily. The draft only changes how fast.
With a temperature, guesses go through speculative sampling instead (`_verify_sampled`),
which keeps the target's sampling distribution exactly.

Each model has its own paged KV cache. Rejected guesses leave stale K/V behind their
sequence's frontier (the first position with no valid K/V). Nothing has to be erased: the
next pass starts at the frontier, and `prefill` writes a position's K/V before attention reads
it, so stale rows are always overwritten before anyone looks at them.

`layer_skip_draft(model, n)` makes a draft with no training: the target's own first `n`
layers, sharing its weights, followed by its final norm and head (self-speculation in the
style of LayerSkip / Draft & Verify, here without the early-exit fine-tune those papers use).
"""

from __future__ import annotations

import copy
import dataclasses
import time
from collections.abc import Iterable
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from .block_manager import BlockManager
from .model_runner import Model, ModelRunner, PagedKVCache, ServeStats
from .scheduler import Scheduler
from .sequence import Sequence


@dataclass
class SpecStats:
    tokens: int  # tokens generated (what the caller gets back)
    target_passes: int  # forward passes of the target, prompt prefill included
    draft_passes: int  # forward passes of the draft, prompt prefill included
    proposed: int  # draft tokens sent to the target for checking
    accepted: int  # of those, how many the target kept
    seconds: float

    @property
    def acceptance_rate(self) -> float:
        return self.accepted / self.proposed if self.proposed else 0.0

    @property
    def tokens_per_target_pass(self) -> float:
        return self.tokens / self.target_passes if self.target_passes else 0.0


def layer_skip_draft(model: Model, n_layer: int) -> Model:
    """The target's first `n_layer` blocks plus its embeddings, final norm and head, as a model.

    Weights are shared with `model`, not copied, so this costs no memory.
    """
    if not 1 <= n_layer <= model.cfg.n_layer:
        raise ValueError(f"n_layer must be in [1, {model.cfg.n_layer}], got {n_layer}")
    draft = copy.copy(model)
    draft._modules = dict(model._modules)
    draft._modules["blocks"] = nn.ModuleList(list(model.blocks)[:n_layer])
    draft.cfg = dataclasses.replace(model.cfg, n_layer=n_layer)
    return draft


def _check_pair(target: Model, draft: Model) -> None:
    if target.cfg.vocab_size != draft.cfg.vocab_size:
        raise ValueError(f"draft vocab {draft.cfg.vocab_size} != target vocab "
                         f"{target.cfg.vocab_size}: they must share a tokenizer")
    if target.wte.weight.device != draft.wte.weight.device:
        raise ValueError("draft and target must be on the same device")


def _probs(logits: torch.Tensor, temperature: float, top_k: int | None) -> torch.Tensor:
    """The sampling distribution `ModelRunner.sample` draws from, row by row."""
    logits = logits / temperature
    if top_k:
        kth = torch.topk(logits, min(top_k, logits.shape[-1]), dim=-1).values[..., -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    return F.softmax(logits.float(), dim=-1)


def _verify_greedy(logits: torch.Tensor, guesses: list[int],
                   stop: frozenset[int]) -> tuple[list[int], int]:
    """Keep guesses while they equal the target's argmax, then add the target's own token.

    Returns (tokens to keep, guesses accepted). A stop token the target agrees with is
    accepted and ends the run.
    """
    pred = logits.argmax(-1).tolist()
    m = 0
    while m < len(guesses) and guesses[m] == pred[m] and guesses[m] not in stop:
        m += 1
    hit_stop = m < len(guesses) and guesses[m] == pred[m]
    return guesses[:m] + [pred[m]], m + hit_stop


def _verify_sampled(p: torch.Tensor, q: torch.Tensor, guesses: list[int], stop: frozenset[int],
                    gen: torch.Generator) -> tuple[list[int], int]:
    """Speculative sampling (Leviathan et al. 2023; Chen et al. 2023).

    `p` [k+1, vocab] is the target's distribution at each guess position plus one more, `q`
    [k, vocab] the draft's, which the guesses were sampled from. Guess x is accepted with
    probability min(1, p(x) / q(x)); at the first rejection the replacement is drawn from
    max(0, p - q), renormalised; if every guess survives, a bonus token is drawn from p[k].
    Each emitted token is then distributed exactly as if sampled from the target alone.
    """
    for i, x in enumerate(guesses):
        if torch.rand((), generator=gen, device=p.device) * q[i, x] < p[i, x]:
            if x in stop:
                return guesses[:i + 1], i + 1
            continue
        residual = (p[i] - q[i]).clamp_min(0)
        if residual.sum() <= 0:  # p == q up to rounding: nothing is left over, use p
            residual = p[i]
        tok = int(torch.multinomial(residual, 1, generator=gen))
        return guesses[:i] + [tok], i
    tok = int(torch.multinomial(p[len(guesses)], 1, generator=gen))
    return guesses + [tok], len(guesses)


@torch.no_grad()
def generate_speculative(target: Model, draft: Model, prompt: list[int], n: int, k: int = 4,
                         stop_tokens: Iterable[int] = (), block_size: int = 16,
                         temperature: float = 0.0, top_k: int | None = None,
                         seed: int = 0) -> tuple[list[int], SpecStats]:
    """Generate up to `n` tokens after `prompt`, `k` draft guesses per target pass.

    With `temperature <= 0` (default) decoding is greedy and the tokens are identical to
    `generate_naive(target, prompt, n, stop_tokens)`. With `temperature > 0` (and optional
    `top_k`) both models sample from the same transform of their logits and guesses go through
    speculative sampling, so the output follows the target's sampling distribution exactly;
    `seed` fixes the run. Generation ends at the first stop token, which is kept in the output.
    """
    if n < 1 or k < 1:
        raise ValueError(f"n and k must be >= 1, got n={n}, k={k}")
    if not prompt:
        raise ValueError("prompt must have at least one token")
    if top_k is not None and top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    _check_pair(target, draft)
    stop = frozenset(stop_tokens)
    greedy = temperature <= 0
    total = len(prompt) + n  # no position at or past this is ever written
    seq = Sequence(prompt=list(prompt), max_new_tokens=n)
    runners = []
    for m in (target, draft):
        bm = BlockManager(-(-total // block_size), block_size)
        bm.allocate(seq)
        bm.reserve(seq, total)
        runners.append(ModelRunner(m, PagedKVCache(m, bm)))
    tgt, drf = runners
    gen = torch.Generator(device=tgt.device).manual_seed(seed)

    def pick(logits: torch.Tensor) -> tuple[int, torch.Tensor | None]:
        if greedy:
            return int(logits.argmax()), None
        dist = _probs(logits, temperature, top_k)
        return int(torch.multinomial(dist, 1, generator=gen)), dist

    t0 = time.perf_counter()
    out = seq.output  # mutated in place: guesses are appended, rejected ones cut off
    out.append(pick(tgt.prefill(seq))[0])
    t_front = len(prompt)  # target has valid K/V for positions < t_front
    drf.prefill(seq, 0, len(prompt))
    d_front = len(prompt)
    t_passes, d_passes, proposed, accepted = 1, 1, 0, 0

    while out[-1] not in stop and len(out) < n:
        base = seq.num_tokens  # position of the first guess
        kk = min(k, n - len(out) - 1)  # never guess past the token budget
        q_rows = []
        for _ in range(kk):  # draft: catch up from its frontier, then guess one token per pass
            tok, dist = pick(drf.prefill(seq, d_front, seq.num_tokens))
            out.append(tok)
            q_rows.append(dist)
            d_front = seq.num_tokens - 1
            d_passes += 1
        # target: one pass from its frontier through every guess; row j predicts position
        # t_front + j + 1, so the prediction for position base + i sits at row base + i - 1 - t_front
        logits = tgt.prefill(seq, t_front, seq.num_tokens, all_logits=True)[base - 1 - t_front:]
        t_passes += 1
        guesses = out[len(out) - kk:]
        if greedy:
            kept, acc = _verify_greedy(logits, guesses, stop)
        else:
            q = torch.stack(q_rows) if q_rows else logits[:0]
            kept, acc = _verify_sampled(_probs(logits, temperature, top_k), q, guesses, stop, gen)
        proposed += kk
        accepted += acc
        del out[len(out) - kk:]
        out.extend(kept)
        t_front = base + len(kept) - 1  # K/V valid through the last kept guess before the end
        d_front = min(d_front, t_front)
    return list(out), SpecStats(len(out), t_passes, d_passes, proposed, accepted,
                                time.perf_counter() - t0)



# -- speculative decoding inside the batched scheduler ------------------------------------

@dataclass
class SpecServeStats(ServeStats):
    proposed: int = 0  # draft guesses sent to the target, over every request
    accepted: int = 0  # of those, how many the target kept
    decode_rows: int = 0  # (request, decode step) pairs: plain decoding emits one token each
    draft_passes: int = 0  # batched draft forward calls, prefill calls included

    @property
    def acceptance_rate(self) -> float:
        return self.accepted / self.proposed if self.proposed else 0.0

    @property
    def tokens_per_decode_row(self) -> float:
        """Tokens a request gets per decode step it is in: 1.0 means the draft never helped."""
        return (self.decode_rows + self.accepted) / self.decode_rows if self.decode_rows else 0.0


class _SpecDecoder:
    """One speculative decode step for a whole batch (see `serve_speculative`)."""

    def __init__(self, tgt: ModelRunner, drf: ModelRunner, sched: Scheduler,
                 temperature: float, top_k: int | None, stop: frozenset[int],
                 gen: torch.Generator):
        self.tgt, self.drf, self.sched = tgt, drf, sched
        self.temperature, self.top_k, self.stop, self.gen = temperature, top_k, stop, gen
        self.greedy = temperature <= 0
        self.d_front: dict[int, int] = {}  # seq id -> draft has K/V for positions below this
        self.proposed = self.accepted = self.rows = self.draft_passes = 0

    def pick(self, logits: torch.Tensor) -> tuple[list[int], torch.Tensor | None]:
        """One token per row of [b, vocab] logits, plus the distribution it was drawn from."""
        if self.greedy:
            return logits.argmax(-1).tolist(), None
        dist = _probs(logits, self.temperature, self.top_k)
        return torch.multinomial(dist, 1, generator=self.gen).squeeze(1).tolist(), dist

    def prefilled(self, seq: Sequence, chunk_start: int, chunk_end: int) -> None:
        """Mirror a target prefill chunk into the draft's cache."""
        self.drf.prefill(seq, chunk_start, chunk_end)
        self.draft_passes += 1
        self.d_front[seq.id] = chunk_end

    def forget(self, seq: Sequence) -> None:
        self.d_front.pop(seq.id, None)  # preempted: its next prefill rewrites both caches

    def step(self, seqs: list[Sequence]) -> list[list[int]]:
        """Draft, verify and return the tokens each sequence keeps (1..k+1 each).

        Guesses are put on `seq.output` while drafting (the runners read tokens from there)
        and taken off again before returning; the caller appends what was kept through the
        scheduler, which applies stop tokens and length limits.
        """
        base = [s.num_tokens for s in seqs]  # position of each sequence's first guess
        kk = [self.sched.lookahead(s) for s in seqs]
        q_rows: list[list[torch.Tensor]] = [[] for _ in seqs]
        # draft, guess 0: catch each draft cache up to the last token and guess once
        live = [i for i in range(len(seqs)) if kk[i] > 0]
        for j in range(max(kk)):
            live = [i for i in live if kk[i] > j]
            group = [seqs[i] for i in live]
            if j == 0:
                rows = self.drf.extend(group, [self.d_front[s.id] for s in group])
                logits = torch.stack([r[-1] for r in rows])
            else:
                logits = self.drf.decode(group)
            self.draft_passes += 1
            toks, dist = self.pick(logits)
            for r, (i, tok) in enumerate(zip(live, toks, strict=True)):
                seqs[i].output.append(tok)
                if dist is not None:
                    q_rows[i].append(dist[r])
        # target: the last real token plus every guess, all sequences in one pass
        rows = self.tgt.extend(seqs, [b - 1 for b in base])
        kept_all = []
        for i, seq in enumerate(seqs):
            guesses = seq.output[len(seq.output) - kk[i]:] if kk[i] else []
            if self.greedy:
                kept, acc = _verify_greedy(rows[i], guesses, self.stop)
            else:
                p = _probs(rows[i], self.temperature, self.top_k)
                q = torch.stack(q_rows[i]) if q_rows[i] else p[:0]
                kept, acc = _verify_sampled(p, q, guesses, self.stop, self.gen)
            del seq.output[len(seq.output) - kk[i]:]
            # the draft ran positions base-1 .. base+kk-2; the target will want base+len(kept)-1
            if kk[i]:
                self.d_front[seq.id] = base[i] - 1 + kk[i]
            self.d_front[seq.id] = min(self.d_front[seq.id], base[i] + len(kept) - 1)
            self.proposed += kk[i]
            self.accepted += acc
            kept_all.append(kept)
        self.rows += len(seqs)
        return kept_all


@torch.no_grad()
def serve_speculative(target: Model, draft: Model, requests: list[tuple[list[int], int]],
                      k: int = 4, max_num_seqs: int = 32, num_blocks: int = 512,
                      block_size: int = 16, enable_prefix_caching: bool = False,
                      enable_chunked_prefill: bool = False, max_num_batched_tokens: int = 512,
                      stop_tokens: Iterable[int] = (), temperature: float = 0.0,
                      top_k: int | None = None, seed: int = 0) -> SpecServeStats:
    """`serve_continuous` with every decode step speculative: draft k, verify in one pass.

    The scheduler is the same one (`num_lookahead_slots=k` gives each decode room for its
    guesses), and both models share its BlockManager: a position lives in the same cache row
    of the target's KV pool and of the draft's, so one block table serves both, and
    preemption, prefix caching and chunked prefill work unchanged. Each decode step:

    1. draft: one ragged `ModelRunner.extend` catches each sequence's draft cache up to its
       last token and guesses once, then batched `decode` calls make the other guesses. A
       sequence near its token limit guesses fewer (`Scheduler.lookahead`).
    2. target: one ragged `extend` over every sequence's last token plus its guesses gives
       logits at each guess position; verification is the same as `generate_speculative`
       (greedy, or speculative sampling with `temperature > 0`).
    3. each sequence keeps its accepted guesses plus the target's own token: 1..k+1 tokens.

    Greedy output is token-for-token what `serve_continuous` gives for the target alone.

    Between steps the target has K/V for every position before a running sequence's last
    token. The draft can lag one position behind that, after a step where every guess was
    accepted (the last guess never went through the draft); step 1 catches it up.
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if top_k is not None and top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    _check_pair(target, draft)
    stop = frozenset(stop_tokens)
    bm = BlockManager(num_blocks, block_size, enable_prefix_caching=enable_prefix_caching)
    sched = Scheduler(bm, max_num_seqs=max_num_seqs, max_prefill_tokens=4096,
                      enable_chunked_prefill=enable_chunked_prefill,
                      max_num_batched_tokens=max_num_batched_tokens, num_lookahead_slots=k)
    tgt = ModelRunner(target, PagedKVCache(target, bm))
    gen = torch.Generator(device=tgt.device).manual_seed(seed)
    spec = _SpecDecoder(tgt, ModelRunner(draft, PagedKVCache(draft, bm)), sched,
                        temperature, top_k, stop, gen)
    seqs = []
    for prompt, n in requests:
        seq = Sequence(prompt=list(prompt), max_new_tokens=n, stop_tokens=stop)
        sched.add(seq)
        seqs.append(seq)
    emitted: dict[int, list[float]] = {s.id: [] for s in seqs}
    t0, passes, stalls = time.perf_counter(), 0, 0
    while sched.has_work:
        decoding = [s for s in sched.running if not sched.is_prefilling(s)]
        batch = sched.schedule()
        if batch.empty:
            raise RuntimeError("scheduler stalled")
        stalls += sum(s not in batch.decode for s in decoding)
        for s in batch.preempted:
            spec.forget(s)
        new_tokens = spec.step(batch.decode) if batch.decode else []
        for seq, chunk in zip(batch.prefill, batch.chunks, strict=True):
            logits = tgt.prefill(seq, chunk.start, chunk.end)
            spec.prefilled(seq, chunk.start, chunk.end)
            if chunk.final:
                new_tokens.append(spec.pick(logits[None])[0])
        emitting = batch.seqs
        before = [len(s.output) for s in emitting]
        sched.update_multi(batch, new_tokens)
        now = time.perf_counter() - t0
        for s, b in zip(emitting, before, strict=True):
            emitted[s.id] += [now] * (len(s.output) - b)
        passes += 1
    ttft = [emitted[s.id][0] for s in seqs]
    itl = [b - a for s in seqs for a, b in zip(emitted[s.id], emitted[s.id][1:])]
    return SpecServeStats(
        f"speculative continuous batching (k={k})", len(requests),
        sum(len(s.output) for s in seqs), time.perf_counter() - t0, passes,
        sched.num_preemptions, {i: s.output for i, s in enumerate(seqs)},
        sched.num_prefill_tokens, bm.prefix_hit_rate, ttft, itl, stalls,
        {i: s.finish_reason for i, s in enumerate(seqs)},
        proposed=spec.proposed, accepted=spec.accepted, decode_rows=spec.rows,
        draft_passes=spec.draft_passes)
