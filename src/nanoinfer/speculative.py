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
from .model_runner import Model, ModelRunner, PagedKVCache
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
