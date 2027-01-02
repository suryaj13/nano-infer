"""An OpenAI-compatible completions server on top of `LLMEngine`, with streaming.

    pip install -e ".[serve]"
    nanoinfer-serve --model models/tiny-shakespeare.pt --port 8000
    curl -N localhost:8000/v1/completions -H 'content-type: application/json' \\
         -d '{"prompt": "ROMEO:", "max_tokens": 64, "stream": true}'

One background task owns the engine. It admits queued requests, runs `engine.step()` in a
worker thread (so the event loop keeps accepting connections during a forward pass), and
routes every new token to its request's queue. HTTP handlers never touch the engine: they
queue adds and aborts, which the loop applies between steps, so there are no races with a
step in flight. Every request in flight shares each forward pass, which is continuous
batching across HTTP clients, even when they ask for different sampling (temperature, top_p,
top_k, seed are per request). When a streaming client disconnects, its generator is closed,
the request is aborted, and its batch slot and KV blocks go to the next request.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
import uuid
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from .engine import LLMEngine
from .sampling import SamplingParams


class CompletionRequest(BaseModel):
    """The subset of OpenAI's completions request this server understands."""

    model: str | None = None
    prompt: str | list[int]
    max_tokens: int = Field(16, ge=1)
    stream: bool = False
    n: int = Field(1, ge=1)
    # per-request sampling; any field left out takes the server's default (--temperature, greedy)
    temperature: float | None = Field(None, ge=0)
    top_p: float | None = Field(None, gt=0, le=1)
    top_k: int | None = Field(None, ge=1)  # not in OpenAI's API; vLLM accepts it too
    seed: int | None = None


@dataclass
class _Pending:
    prompt: list[int]
    max_tokens: int
    sampling: SamplingParams | None = None
    queue: asyncio.Queue = field(default_factory=asyncio.Queue)
    request_id: str = field(default_factory=lambda: uuid.uuid4().hex)


class AsyncEngine:
    """Drive an `LLMEngine` from asyncio. `generate()` streams one request's tokens."""

    def __init__(self, engine: LLMEngine):
        self.engine = engine
        self._adds: list[_Pending] = []
        self._aborts: set[str] = set()
        self._queues: dict[str, asyncio.Queue] = {}
        self._wake = asyncio.Event()
        self._task: asyncio.Task | None = None
        self.peak_running = 0  # most requests ever decoded in one step, for tests and /health

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.get_running_loop().create_task(self._loop())

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    async def generate(self, prompt: list[int], max_tokens: int,
                       sampling: SamplingParams | None = None
                       ) -> AsyncIterator[tuple[int, str | None]]:
        """Yield (token, finish_reason) as tokens are produced; finish_reason is set on the last.

        Raises ValueError up front if the engine would refuse the request. Closing the iterator
        early (a client disconnect) aborts the request.
        """
        self._validate(prompt, max_tokens)
        self.start()
        req = _Pending(list(prompt), max_tokens, sampling)
        self._adds.append(req)
        self._wake.set()
        finished = False
        try:
            while True:
                item = await req.queue.get()
                if isinstance(item, Exception):
                    raise item
                token, reason = item
                finished = reason is not None
                yield token, reason
                if finished:
                    return
        finally:
            if not finished:
                self._aborts.add(req.request_id)
                self._wake.set()

    def _validate(self, prompt: list[int], max_tokens: int) -> None:
        if not prompt:
            raise ValueError("prompt must have at least one token")
        if max_tokens < 1:
            raise ValueError(f"max_tokens must be >= 1, got {max_tokens}")
        bm = self.engine.blocks
        if bm.blocks_needed(len(prompt) + max_tokens) > bm.num_blocks:
            raise ValueError(f"prompt + max_tokens = {len(prompt) + max_tokens} tokens can never "
                             f"fit in the KV cache ({bm.num_blocks * bm.block_size} slots)")

    def _apply_pending(self) -> None:
        for rid in self._aborts:
            self.engine.abort(rid)  # False if it already finished: nothing to do
            self._queues.pop(rid, None)
        self._aborts.clear()
        for req in self._adds:
            try:
                self.engine.add_request(req.prompt, req.max_tokens, request_id=req.request_id,
                                        sampling=req.sampling)
            except ValueError as e:
                req.queue.put_nowait(e)
                continue
            self._queues[req.request_id] = req.queue
        self._adds.clear()

    async def _loop(self) -> None:
        while True:
            self._apply_pending()
            if not self.engine.has_unfinished:
                self._wake.clear()
                await self._wake.wait()
                continue
            try:
                outs = await asyncio.to_thread(self.engine.step)
            except Exception as e:  # fail every waiter instead of leaving them hanging
                for q in self._queues.values():
                    q.put_nowait(RuntimeError(f"engine step failed: {e}"))
                self._queues.clear()
                raise
            self.peak_running = max(self.peak_running, len(outs))
            for o in outs:
                q = self._queues.get(o.request_id)
                if q is not None:
                    q.put_nowait((o.token, o.finish_reason))
                if o.finished:
                    self._queues.pop(o.request_id, None)


def create_app(engine: LLMEngine, encode: Callable[[str], list[int]],
               make_decoder: Callable[[], Callable[[int], str]], model_name: str = "nano-infer"):
    """FastAPI app with `POST /v1/completions` (OpenAI shape, `stream` optional),
    `GET /v1/models` and `GET /health`.

    `make_decoder()` returns a fresh per-request `token -> text` function, so tokenizers that
    need to hold back partial UTF-8 (Qwen's `StreamDecoder`) can keep state per stream.
    """
    from contextlib import asynccontextmanager

    from fastapi import FastAPI, HTTPException
    from fastapi.responses import JSONResponse, StreamingResponse
    aengine = AsyncEngine(engine)

    @asynccontextmanager
    async def lifespan(app):
        aengine.start()
        yield
        await aengine.stop()

    app = FastAPI(title="nano-infer", lifespan=lifespan)
    app.state.engine = aengine

    def _check(req: CompletionRequest) -> tuple[list[int], SamplingParams | None]:
        if req.n != 1:
            raise HTTPException(400, "n > 1 is not supported")
        ids = req.prompt if isinstance(req.prompt, list) else encode(req.prompt)
        try:
            aengine._validate(ids, req.max_tokens)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        return ids, _sampling(req)

    def _sampling(req: CompletionRequest) -> SamplingParams | None:
        """The request's SamplingParams, or None if it sets none (use the server's defaults)."""
        fields = (req.temperature, req.top_p, req.top_k, req.seed)
        if all(f is None for f in fields):
            return None
        r = engine.runner
        return SamplingParams(
            temperature=r.temperature if req.temperature is None else req.temperature,
            top_k=r.top_k if req.top_k is None else req.top_k,
            top_p=1.0 if req.top_p is None else req.top_p, seed=req.seed)

    def _chunk(cid: str, created: int, text: str, reason: str | None) -> dict:
        return {"id": cid, "object": "text_completion", "created": created, "model": model_name,
                "choices": [{"index": 0, "text": text, "finish_reason": reason,
                             "logprobs": None}]}

    @app.post("/v1/completions")
    async def completions(req: CompletionRequest):
        ids, sampling = _check(req)
        cid, created = f"cmpl-{uuid.uuid4().hex[:24]}", int(time.time())
        decode = make_decoder()
        if req.stream:
            async def events():
                async for token, reason in aengine.generate(ids, req.max_tokens, sampling):
                    yield f"data: {json.dumps(_chunk(cid, created, decode(token), reason))}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(events(), media_type="text/event-stream")
        parts, reason, n = [], None, 0
        async for token, reason in aengine.generate(ids, req.max_tokens, sampling):
            parts.append(decode(token))
            n += 1
        body = _chunk(cid, created, "".join(parts), reason)
        body["usage"] = {"prompt_tokens": len(ids), "completion_tokens": n,
                         "total_tokens": len(ids) + n}
        return JSONResponse(body)

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": model_name, "object": "model",
                                            "owned_by": "nano-infer"}]}

    @app.get("/health")
    async def health():
        return {"running": engine.num_running, "waiting": engine.num_waiting,
                "free_blocks": engine.blocks.num_free, "num_blocks": engine.blocks.num_blocks,
                "steps": engine.num_steps, "peak_batch": aengine.peak_running}

    return app


def main(argv: list[str] | None = None) -> None:
    import uvicorn

    from .model import load

    p = argparse.ArgumentParser(prog="nanoinfer-serve", description=__doc__.split("\n")[0])
    p.add_argument("--model", default="models/tiny-shakespeare.pt",
                   help="a checkpoint saved by scripts/train_tiny.py")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--max-num-seqs", type=int, default=32)
    p.add_argument("--num-blocks", type=int, default=1024)
    p.add_argument("--temperature", type=float, default=0.0,
                   help="default for requests that don't set their own (0 = greedy)")
    p.add_argument("--enable-prefix-caching", action="store_true")
    a = p.parse_args(argv)
    model, tok, _ = load(a.model)
    engine = LLMEngine(model, max_num_seqs=a.max_num_seqs, num_blocks=a.num_blocks,
                       enable_prefix_caching=a.enable_prefix_caching, temperature=a.temperature)
    app = create_app(engine, tok.encode, lambda: lambda t: tok.decode([t]),
                     model_name=a.model.rsplit("/", 1)[-1])
    uvicorn.run(app, host=a.host, port=a.port)


if __name__ == "__main__":
    main()
