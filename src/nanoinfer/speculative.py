"""Greedy speculative decoding on the paged KV cache.

A cheap draft model guesses the next `k` tokens one at a time; the target model then checks
all of them in a single forward pass (one `prefill` over the k guesses, with logits after
every position). The target keeps the longest run of guesses that match its own argmax, then
adds one token of its own: the correction at the first mismatch, or a bonus token if every
guess was right. So each target pass yields between 1 and k+1 tokens, and the output is
exactly what the target alone would produce greedily. The draft only changes how fast.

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


@torch.no_grad()
def generate_speculative(target: Model, draft: Model, prompt: list[int], n: int, k: int = 4,
                         stop_tokens: Iterable[int] = (),
                         block_size: int = 16) -> tuple[list[int], SpecStats]:
    """Generate up to `n` tokens after `prompt`, greedily, `k` draft guesses per target pass.

    Returns the tokens (identical to `generate_naive(target, prompt, n, stop_tokens)`) and
    the pass counts. Generation ends at the first stop token, which is kept in the output.
    """
    if n < 1 or k < 1:
        raise ValueError(f"n and k must be >= 1, got n={n}, k={k}")
    if not prompt:
        raise ValueError("prompt must have at least one token")
    _check_pair(target, draft)
    stop = frozenset(stop_tokens)
    total = len(prompt) + n  # no position at or past this is ever written
    seq = Sequence(prompt=list(prompt), max_new_tokens=n)
    runners = []
    for m in (target, draft):
        bm = BlockManager(-(-total // block_size), block_size)
        bm.allocate(seq)
        bm.reserve(seq, total)
        runners.append(ModelRunner(m, PagedKVCache(m, bm)))
    tgt, drf = runners

    t0 = time.perf_counter()
    out = seq.output  # mutated in place: guesses are appended, rejected ones cut off
    out.append(int(tgt.prefill(seq).argmax()))
    t_front = len(prompt)  # target has valid K/V for positions < t_front
    drf.prefill(seq, 0, len(prompt))
    d_front = len(prompt)
    t_passes, d_passes, proposed, accepted = 1, 1, 0, 0

    while out[-1] not in stop and len(out) < n:
        base = seq.num_tokens  # position of the first guess
        kk = min(k, n - len(out) - 1)  # never guess past the token budget
        for _ in range(kk):  # draft: catch up from its frontier, then guess one token per pass
            out.append(int(drf.prefill(seq, d_front, seq.num_tokens).argmax()))
            d_front = seq.num_tokens - 1
            d_passes += 1
        # target: one pass from its frontier through every guess; row j predicts position
        # t_front + j + 1, so the prediction for position base + i sits at row base + i - 1 - t_front
        logits = tgt.prefill(seq, t_front, seq.num_tokens, all_logits=True)
        t_passes += 1
        pred = logits[base - 1 - t_front:].argmax(-1).tolist()  # kk + 1 target tokens
        guesses = out[len(out) - kk:]
        m = 0
        while m < kk and guesses[m] == pred[m] and guesses[m] not in stop:
            m += 1
        proposed += kk
        # a stop token the target agrees with is accepted too, and ends the run
        hit_stop = m < kk and guesses[m] == pred[m]
        accepted += m + hit_stop
        del out[len(out) - kk + m:]
        out.append(pred[m])
        t_front = base + m  # K/V valid up to and including the last accepted guess
        d_front = min(d_front, t_front)
    return list(out), SpecStats(len(out), t_passes, d_passes, proposed, accepted,
                                time.perf_counter() - t0)
