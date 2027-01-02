"""An online serving engine: requests arrive while others are mid-generation.

`serve_continuous` takes every request up front. A real server doesn't get that: requests
show up one at a time, users disconnect, and tokens have to go out as soon as they exist.
`LLMEngine` is the same scheduler, block manager and model runner behind an incremental API,
the way vLLM's `LLMEngine` sits under its HTTP server:

    engine = LLMEngine(model)
    rid = engine.add_request(prompt_ids, max_new_tokens=64)
    while engine.has_unfinished:
        for out in engine.step():          # one forward pass
            print(out.request_id, out.token, out.finished)
    engine.abort(rid)                      # free its slot and KV blocks at any point

Each request may carry its own `SamplingParams` (temperature, top-k, top-p, seed); greedy and
sampled requests share the same forward passes.

`add_request` and `abort` may be called between any two `step` calls. A request added
mid-run joins the next step (continuous batching), and an aborted one gives its batch slot
and blocks back right away, whether it was still waiting, mid-prefill or decoding.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from .block_manager import BlockManager
from .model_runner import Model, ModelRunner, PagedKVCache
from .sampling import SamplingParams
from .scheduler import Scheduler
from .sequence import Sequence


@dataclass(frozen=True)
class StepOutput:
    """One new token for one request, as a server would stream it."""

    request_id: str
    token: int
    finished: bool
    finish_reason: str | None  # "stop", "length", or None while still running


class LLMEngine:
    """Incremental continuous batching over the paged KV cache.

    Takes the same knobs as `serve_continuous` (batch slots, cache size, prefix caching,
    chunked prefill, int8 KV, sampling). The sampling keywords are the default for requests
    added without their own `SamplingParams`.
    """

    def __init__(self, model: Model, max_num_seqs: int = 32, num_blocks: int = 512,
                 block_size: int = 16, enable_prefix_caching: bool = False,
                 enable_chunked_prefill: bool = False, max_num_batched_tokens: int = 512,
                 stop_tokens: Iterable[int] = (), kv_dtype: str | None = None,
                 max_prefill_tokens: int = 4096, **sampling):
        self.stop_tokens = frozenset(stop_tokens)
        self.blocks = BlockManager(num_blocks, block_size,
                                   enable_prefix_caching=enable_prefix_caching)
        self.scheduler = Scheduler(self.blocks, max_num_seqs=max_num_seqs,
                                   max_prefill_tokens=max_prefill_tokens,
                                   enable_chunked_prefill=enable_chunked_prefill,
                                   max_num_batched_tokens=max_num_batched_tokens)
        self.runner = ModelRunner(model, PagedKVCache(model, self.blocks, kv_dtype=kv_dtype),
                                  **sampling)
        self._seqs: dict[str, Sequence] = {}  # unfinished requests only
        self._next_id = 0
        self.num_steps = 0

    def add_request(self, prompt: list[int], max_new_tokens: int,
                    request_id: str | None = None,
                    sampling: SamplingParams | None = None) -> str:
        """Queue a request; it joins the batch at the next `step`. Returns its id.

        `sampling` overrides the engine's sampling settings for this request only. With a seed,
        the request's tokens are the same whatever else is in its batches.

        Raises ValueError for an empty prompt, a non-positive token budget, a duplicate id,
        or a request that could never fit in the KV cache (it would wait forever otherwise).
        """
        if not prompt:
            raise ValueError("prompt must have at least one token")
        if max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")
        if request_id is None:
            request_id = f"req-{self._next_id}"
            self._next_id += 1
        if request_id in self._seqs:
            raise ValueError(f"request {request_id!r} is already running")
        if sampling is not None and not isinstance(sampling, SamplingParams):
            raise TypeError(f"sampling must be SamplingParams, got {type(sampling).__name__}")
        seq = Sequence(prompt=list(prompt), max_new_tokens=max_new_tokens,
                       stop_tokens=self.stop_tokens, sampling=sampling,
                       gen=sampling.generator(self.runner.device) if sampling else None)
        self.scheduler.add(seq)  # raises if it can never fit
        self._seqs[request_id] = seq
        return request_id

    def abort(self, request_id: str) -> bool:
        """Drop a request (e.g. the client disconnected). Returns False if it isn't running.

        Its batch slot and KV blocks are free for the very next step. With prefix caching,
        full blocks it already prefilled stay findable for later requests, as after a finish.
        """
        seq = self._seqs.pop(request_id, None)
        if seq is None:
            return False
        self.scheduler.abort(seq)
        seq.finish_reason = "abort"
        return True

    @property
    def has_unfinished(self) -> bool:
        return bool(self._seqs)

    @property
    def num_waiting(self) -> int:
        return len(self.scheduler.waiting)

    @property
    def num_running(self) -> int:
        return len(self.scheduler.running)

    def step(self) -> list[StepOutput]:
        """Run one forward pass; returns the tokens it produced, one per emitting request.

        A request whose prompt is still being prefilled in chunks emits nothing that step.
        Returns [] when there is nothing to do.
        """
        if not self.scheduler.has_work:
            return []
        batch = self.scheduler.schedule()
        if batch.empty:
            raise RuntimeError("scheduler stalled")
        emitting = batch.seqs
        self.scheduler.update(batch, self.runner.step(batch))
        self.num_steps += 1
        ids = {seq.id: rid for rid, seq in self._seqs.items()}
        outs = []
        for seq in emitting:
            rid = ids[seq.id]
            outs.append(StepOutput(rid, seq.output[-1], seq.done, seq.finish_reason))
            if seq.done:
                del self._seqs[rid]
        return outs

    def output(self, request_id: str) -> list[int]:
        """Tokens generated so far for a request that is still running."""
        return list(self._seqs[request_id].output)


__all__ = ["LLMEngine", "StepOutput"]
