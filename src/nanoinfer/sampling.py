"""Per-request sampling: each request in a batch can have its own temperature, top-k, top-p
and seed, the way vLLM's `SamplingParams` works.

One forward pass produces a row of logits per request. Greedy rows take an argmax together; each
sampled row applies its own temperature, top-k and top-p and draws from its own distribution. A
request with a `seed` owns a `torch.Generator` that only its tokens ever consume, so its output
depends on the seed and the model, not on which other requests share its batches, how big the
batch is, or whether it was preempted and recomputed. A request without a seed draws from the
runner's shared generator, which is reproducible only for the same sequence of batches.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class SamplingParams:
    """How to pick each next token for one request.

    temperature <= 0 is greedy (argmax) and ignores the other fields. top_k keeps the k most
    likely tokens (None = all). top_p keeps the smallest set of most likely tokens whose
    probability sums to at least top_p (1.0 = all). Both filters apply after temperature, top-k
    first, as in vLLM and Hugging Face.
    """

    temperature: float = 0.0
    top_k: int | None = None
    top_p: float = 1.0
    seed: int | None = None

    def __post_init__(self):
        if self.temperature < 0:
            raise ValueError(f"temperature must be >= 0, got {self.temperature}")
        if self.top_k is not None and self.top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {self.top_k}")
        if not 0.0 < self.top_p <= 1.0:
            raise ValueError(f"top_p must be in (0, 1], got {self.top_p}")

    @property
    def greedy(self) -> bool:
        return self.temperature <= 0

    def generator(self, device: torch.device | str) -> torch.Generator | None:
        """A fresh generator for this request if it is seeded, else None (use the shared one)."""
        if self.seed is None or self.greedy:
            return None
        return torch.Generator(device=device).manual_seed(self.seed)


def probs(logits: torch.Tensor, params: SamplingParams) -> torch.Tensor:
    """The distribution a sampled request draws from: softmax(logits / T), then top-k, then
    top-p, renormalised. `logits` is [..., vocab]. Greedy params are not allowed here."""
    if params.greedy:
        raise ValueError("greedy params have no sampling distribution")
    logits = logits.float() / params.temperature
    if params.top_k is not None and params.top_k < logits.shape[-1]:
        kth = torch.topk(logits, params.top_k, dim=-1).values[..., -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    p = F.softmax(logits, dim=-1)
    if params.top_p < 1.0:
        p = _top_p(p, params.top_p)
    return p


# Sorting a 150k-token vocabulary costs milliseconds per row on a CPU, and the nucleus is nearly
# always a few hundred tokens at most. So look at the top _NUCLEUS_GUESS first and sort the whole
# vocabulary only for rows whose top tokens don't reach top_p. Same kept set either way.
_NUCLEUS_GUESS = 512


def _top_p(p: torch.Tensor, top_p: float) -> torch.Tensor:
    """Zero every token outside the smallest most-likely prefix of `p` with mass >= top_p."""
    k = p.shape[-1]
    if k > _NUCLEUS_GUESS:
        head = torch.topk(p, _NUCLEUS_GUESS, dim=-1)  # sorted, largest first
        if bool((head.values.sum(dim=-1) >= top_p).all()):
            sp, idx = head
        else:
            sp, idx = p.sort(dim=-1, descending=True)
    else:
        sp, idx = p.sort(dim=-1, descending=True)
    # keep a token if the mass strictly before it is below top_p: the most likely token is always
    # kept, and the kept set is the smallest prefix reaching top_p
    before = sp.cumsum(dim=-1) - sp
    sp = sp.masked_fill(before >= top_p, 0.0)
    out = torch.zeros_like(p).scatter(-1, idx, sp)
    return out / out.sum(dim=-1, keepdim=True)


def sample_rows(logits: torch.Tensor, params: list[SamplingParams],
                gens: list[torch.Generator | None], shared: torch.Generator) -> list[int]:
    """One token per row of `logits` [B, vocab], row i sampled under `params[i]`.

    `gens[i]` is row i's own generator (seeded request) or None to draw from `shared`. Greedy rows
    are one batched argmax; each sampled row consumes exactly one draw from its generator.
    """
    if logits.dim() == 1:
        logits = logits[None]
    if not (len(params) == len(gens) == logits.shape[0]):
        raise ValueError(f"{logits.shape[0]} rows but {len(params)} params, {len(gens)} gens")
    out = logits.argmax(-1).tolist()
    for i, (sp, g) in enumerate(zip(params, gens, strict=True)):
        if not sp.greedy:
            out[i] = int(torch.multinomial(probs(logits[i], sp), 1,
                                           generator=g if g is not None else shared))
    return out


__all__ = ["SamplingParams", "probs", "sample_rows"]
