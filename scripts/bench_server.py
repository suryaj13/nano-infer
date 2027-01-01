"""What does the HTTP server cost? The same requests through `LLMEngine` directly and through
`nanoinfer.server` over a real socket, with one streaming client per request.

All requests start at once in both cases. The server run measures what a client sees: time to
first streamed token and total tokens/sec including HTTP, JSON and SSE framing. Outputs are
checked to be identical to the direct run.

    python scripts/bench_server.py --requests 32 --batch 16
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path

import httpx
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from bench_online import make_requests

from nanoinfer.engine import LLMEngine
from nanoinfer.model import load


def direct(model, reqs, batch: int):
    engine = LLMEngine(model, max_num_seqs=batch, num_blocks=1024)
    rid = {engine.add_request(p, n): i for i, (p, n) in enumerate(reqs)}
    out: dict[int, list[int]] = {i: [] for i in range(len(reqs))}
    first: dict[int, float] = {}
    t0 = time.perf_counter()
    while engine.has_unfinished:
        outs = engine.step()
        now = time.perf_counter() - t0
        for o in outs:
            i = rid[o.request_id]
            out[i].append(o.token)
            first.setdefault(i, now)
    return time.perf_counter() - t0, [first[i] for i in range(len(reqs))], out, engine.num_steps


async def _client(c: httpx.AsyncClient, url: str, prompt: list[int], n: int, t0: float):
    first, toks = None, []
    body = {"prompt": prompt, "max_tokens": n, "stream": True}
    async with c.stream("POST", url, json=body) as r:
        r.raise_for_status()
        async for line in r.aiter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            ev = json.loads(line.removeprefix("data: "))
            toks.append(ev["choices"][0]["text"])
            if first is None:
                first = time.perf_counter() - t0
    return first, toks


def over_http(reqs, batch: int, ckpt: str):
    """Start `nanoinfer-serve` in its own process (so clients don't share its GIL) and stream
    every request through it at once."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    proc = subprocess.Popen([sys.executable, "-m", "nanoinfer.server", "--model", ckpt,
                             "--port", str(port), "--max-num-seqs", str(batch),
                             "--num-blocks", "1024"],
                            env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(500):
            try:
                httpx.get(f"{base}/health", timeout=1)
                break
            except httpx.TransportError:
                time.sleep(0.02)

        async def run():
            limits = httpx.Limits(max_connections=len(reqs))
            async with httpx.AsyncClient(timeout=120, limits=limits) as c:
                t0 = time.perf_counter()
                res = await asyncio.gather(*(_client(c, f"{base}/v1/completions", p, n, t0)
                                             for p, n in reqs))
                return time.perf_counter() - t0, res

        wall, res = asyncio.run(run())
        steps = httpx.get(f"{base}/health").json()["steps"]
    finally:
        proc.terminate()
        proc.wait(timeout=10)
    return wall, [r[0] for r in res], {i: r[1] for i, r in enumerate(res)}, steps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", type=int, default=32)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--repeats", type=int, default=3, help="report the median wall-clock run")
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    model, tok, _ = load(str(ROOT / "models" / "tiny-shakespeare.pt"))
    text = (ROOT / "data" / "tinyshakespeare.txt").read_text()
    reqs = make_requests(text, tok, a.requests)
    total = sum(n for _, n in reqs)
    print(f"{a.requests} requests, {total} output tokens, batch {a.batch}, "
          f"{torch.get_num_threads()} CPU threads, median of {a.repeats}")

    runs = sorted((direct(model, reqs, a.batch) for _ in range(a.repeats)), key=lambda r: r[0])
    d_wall, d_first, d_out, d_steps = runs[len(runs) // 2]
    ckpt = str(ROOT / "models" / "tiny-shakespeare.pt")
    hruns = sorted((over_http(reqs, a.batch, ckpt) for _ in range(a.repeats)),
                   key=lambda r: r[0])
    h_wall, h_first, h_out, steps = hruns[len(hruns) // 2]
    for i in range(len(reqs)):
        assert "".join(h_out[i]) == tok.decode(d_out[i]), f"request {i} differs over HTTP"
    print("| path | tokens/sec | TTFT p50 | TTFT max | engine steps |")
    print("|---|---|---|---|---|")
    for name, wall, first, nsteps in (("LLMEngine, in process", d_wall, d_first, d_steps),
                                      ("HTTP + SSE, server in its own process", h_wall, h_first,
                                       steps)):
        print(f"| {name} | {total / wall:,.0f} | {statistics.median(first) * 1000:.1f} ms | "
              f"{max(first) * 1000:.1f} ms | {nsteps} |")
    print("outputs identical over HTTP")


if __name__ == "__main__":
    main()
