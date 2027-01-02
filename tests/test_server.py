"""The OpenAI-compatible server: exact outputs, batching across clients, abort on disconnect."""

import asyncio
import json
import socket
import threading
import time

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx")

from nanoinfer.engine import LLMEngine
from nanoinfer.model import GPT, CharTokenizer, GPTConfig
from nanoinfer.model_runner import generate_naive
from nanoinfer.server import AsyncEngine, create_app

CHARS = "abcdefghijklmnopqrstuvwxyz ABCDEFGHIJKLMNOPQRSTUVW"  # 50 symbols, one per token id
TOK = CharTokenizer(CHARS)


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return GPT(GPTConfig(vocab_size=50, block_size=128, n_layer=2, n_head=2, n_embd=32)).eval()


def _app(model, **kw):
    engine = LLMEngine(model, max_num_seqs=kw.pop("max_num_seqs", 8),
                       num_blocks=kw.pop("num_blocks", 64), block_size=8, **kw)
    return engine, create_app(engine, TOK.encode, lambda: lambda t: TOK.decode([t]), "tiny")


async def _post(app, body, stream=False):
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
        r = await c.post("/v1/completions", json={**body, "stream": stream})
        return r


def _events(text: str) -> list:
    out = []
    for block in text.strip().split("\n\n"):
        assert block.startswith("data: ")
        data = block.removeprefix("data: ")
        out.append(data if data == "[DONE]" else json.loads(data))
    return out


def test_completion_matches_naive_greedy(model):
    _, app = _app(model)

    async def run():
        r = await _post(app, {"prompt": "hello world", "max_tokens": 20})
        await app.state.engine.stop()
        return r

    r = asyncio.run(run())
    assert r.status_code == 200
    body = r.json()
    want = generate_naive(model, TOK.encode("hello world"), 20)
    assert body["choices"][0]["text"] == TOK.decode(want)
    assert body["choices"][0]["finish_reason"] == "length"
    assert body["usage"] == {"prompt_tokens": 11, "completion_tokens": 20, "total_tokens": 31}
    assert body["object"] == "text_completion" and body["model"] == "tiny"


def test_streaming_sends_one_event_per_token_then_done(model):
    _, app = _app(model)

    async def run():
        r = await _post(app, {"prompt": [1, 2, 3], "max_tokens": 7}, stream=True)
        await app.state.engine.stop()
        return r

    r = asyncio.run(run())
    assert r.headers["content-type"].startswith("text/event-stream")
    ev = _events(r.text)
    assert ev[-1] == "[DONE]" and len(ev) == 8
    chunks = ev[:-1]
    assert "".join(c["choices"][0]["text"] for c in chunks) == TOK.decode(
        generate_naive(model, [1, 2, 3], 7))
    assert [c["choices"][0]["finish_reason"] for c in chunks] == [None] * 6 + ["length"]
    assert len({c["id"] for c in chunks}) == 1


def test_concurrent_clients_share_forward_passes_and_stay_exact(model):
    engine, app = _app(model, max_num_seqs=8)
    prompts = [f"prompt number {i} " * (1 + i % 3) for i in range(8)]

    async def run():
        rs = await asyncio.gather(*(_post(app, {"prompt": p, "max_tokens": 24}) for p in prompts))
        await app.state.engine.stop()
        return rs

    rs = asyncio.run(run())
    for p, r in zip(prompts, rs, strict=True):
        assert r.json()["choices"][0]["text"] == TOK.decode(
            generate_naive(model, TOK.encode(p), 24))
    assert app.state.engine.peak_running > 1  # requests were decoded together
    assert engine.num_steps < 8 * 24  # far fewer passes than serving them one by one
    assert engine.blocks.num_free == 64


def test_stop_tokens_end_the_completion(model):
    prompt = TOK.encode("stop here")
    ref = generate_naive(model, prompt, 30)
    _, app = _app(model, stop_tokens=[ref[4]])

    async def run():
        r = await _post(app, {"prompt": prompt, "max_tokens": 30})
        await app.state.engine.stop()
        return r

    body = asyncio.run(run()).json()
    assert body["choices"][0]["finish_reason"] == "stop"
    assert body["usage"]["completion_tokens"] == ref.index(ref[4]) + 1


@pytest.mark.parametrize("body,needle", [
    ({"prompt": "", "max_tokens": 4}, "at least one token"),
    ({"prompt": "a" * 200, "max_tokens": 400}, "never fit"),
    ({"prompt": "a", "max_tokens": 4, "n": 2}, "n > 1"),
])
def test_bad_requests_get_400(model, body, needle):
    engine, app = _app(model)
    r = asyncio.run(_post(app, body))
    assert r.status_code == 400 and needle in r.json()["detail"]
    assert not engine.has_unfinished


@pytest.mark.parametrize("extra", [{"max_tokens": 0}, {"temperature": -1}, {"top_p": 0},
                                   {"top_p": 1.5}, {"top_k": 0}])
def test_invalid_fields_are_422(model, extra):
    engine, app = _app(model)
    assert asyncio.run(_post(app, {"prompt": "a", "max_tokens": 4, **extra})).status_code == 422
    assert not engine.has_unfinished


def test_per_request_sampling(model):
    """On a greedy server: a seeded sampled request is reproducible and differs from greedy,
    temperature 0 and top_k=1 are still greedy, and all of them batch together."""
    _, app = _app(model)
    prompt = "hello world"
    ref = TOK.decode(generate_naive(model, TOK.encode(prompt), 24))
    hot = {"temperature": 1.5, "seed": 7}

    async def run():
        bodies = [{"prompt": prompt, "max_tokens": 24, **extra}
                  for extra in ({}, hot, hot, {"temperature": 0}, {"temperature": 2, "top_k": 1},
                                {"temperature": 1.5, "seed": 8})]
        rs = await asyncio.gather(*(_post(app, b) for b in bodies))
        peak = app.state.engine.peak_running
        await app.state.engine.stop()
        return [r.json()["choices"][0]["text"] for r in rs], peak

    (greedy, s1, s2, t0, k1, other), peak = asyncio.run(run())
    assert greedy == t0 == k1 == ref
    assert s1 == s2 != ref
    assert other != s1
    assert peak > 1  # greedy and sampled requests shared forward passes


def test_closing_the_stream_aborts_the_request(model):
    engine = LLMEngine(model, max_num_seqs=4, num_blocks=64, block_size=8)

    async def run():
        aengine = AsyncEngine(engine)
        gen = aengine.generate([1, 2, 3], 60)
        got = [await gen.__anext__() for _ in range(3)]
        await gen.aclose()  # what Starlette does when the client goes away
        for _ in range(200):  # the loop applies the abort between steps
            if not engine.has_unfinished:
                break
            await asyncio.sleep(0.005)
        # the freed slot serves the next request, exactly
        toks = [t async for t, _ in aengine.generate([4, 5], 10)]
        await aengine.stop()
        return got, toks

    got, toks = asyncio.run(run())
    assert [t for t, _ in got] == generate_naive(model, [1, 2, 3], 3)
    assert toks == generate_naive(model, [4, 5], 10)
    assert not engine.has_unfinished and engine.blocks.num_free == 64


def test_client_disconnect_over_a_real_socket_frees_the_slot(model):
    uvicorn = pytest.importorskip("uvicorn")
    engine, app = _app(model, num_blocks=64)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        for _ in range(200):
            try:
                httpx.get(f"{base}/health", timeout=1)
                break
            except httpx.TransportError:
                time.sleep(0.02)
        with httpx.stream("POST", f"{base}/v1/completions", timeout=10,
                          json={"prompt": "abc", "max_tokens": 100, "stream": True}) as r:
            lines = r.iter_lines()
            first = next(line for line in lines if line.startswith("data: "))
            assert json.loads(first.removeprefix("data: "))["choices"][0]["finish_reason"] is None
        # the client hung up after one token; the server must abort and free everything
        deadline = time.time() + 5
        while time.time() < deadline:
            h = httpx.get(f"{base}/health").json()
            if h["running"] == 0 and h["waiting"] == 0:
                break
            time.sleep(0.02)
        assert h["running"] == 0 and h["free_blocks"] == 64
        assert engine.num_steps < 100  # it did not run the request to completion
        assert httpx.get(f"{base}/v1/models").json()["data"][0]["id"] == "tiny"
    finally:
        server.should_exit = True
        thread.join(timeout=5)
