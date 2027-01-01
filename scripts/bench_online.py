"""Online serving benchmark: requests arrive over time (Poisson), not all at t=0.

Every other benchmark here hands the engine all its requests up front, which measures
throughput but says nothing about what a user waits for when traffic keeps coming. This one
replays one seeded arrival trace in real time through `LLMEngine` at several request rates,
once with continuous batching and once one request at a time, and reports latency measured
from each request's *arrival*: time to first token (TTFT, includes queueing) and the gap
between tokens (ITL). Greedy outputs are checked against `serve_continuous` before printing.

    python scripts/bench_online.py --requests 64 --rates 4 8 16 --batch 16
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nanoinfer.engine import LLMEngine
from nanoinfer.model import load
from nanoinfer.model_runner import serve_continuous


def make_requests(text: str, tok, n: int, seed: int = 0) -> list[tuple[list[int], int]]:
    """Same request mix as bench_serving.py: 16-96 char prompts, long-tailed outputs."""
    rng = random.Random(seed)
    reqs = []
    for _ in range(n):
        plen = rng.randint(16, 96)
        start = rng.randrange(len(text) - plen)
        out = min(int(rng.expovariate(1 / 60)) + 4, 256 - plen)
        reqs.append((tok.encode(text[start: start + plen]), out))
    return reqs


def poisson_arrivals(n: int, rate: float, seed: int = 0) -> list[float]:
    """Arrival times in seconds for `n` requests at `rate` requests/s on average."""
    rng, t, out = random.Random(seed), 0.0, []
    for _ in range(n):
        t += rng.expovariate(rate)
        out.append(t)
    return out


def replay(model, reqs, arrivals, max_num_seqs: int, num_blocks: int = 1024) -> dict:
    """Serve `reqs` arriving at `arrivals` (s) in real time; returns outputs and latencies."""
    engine = LLMEngine(model, max_num_seqs=max_num_seqs, num_blocks=num_blocks)
    rid_of: dict[str, int] = {}
    times: dict[int, list[float]] = {i: [] for i in range(len(reqs))}
    outputs: dict[int, list[int]] = {i: [] for i in range(len(reqs))}
    nxt, t0 = 0, time.perf_counter()
    while nxt < len(reqs) or engine.has_unfinished:
        now = time.perf_counter() - t0
        while nxt < len(reqs) and arrivals[nxt] <= now:
            rid_of[engine.add_request(*reqs[nxt])] = nxt
            nxt += 1
        if not engine.has_unfinished:  # idle until the next arrival
            time.sleep(max(0.0, arrivals[nxt] - now))
            continue
        outs = engine.step()
        done = time.perf_counter() - t0
        for o in outs:
            i = rid_of[o.request_id]
            times[i].append(done)
            outputs[i].append(o.token)
    wall = time.perf_counter() - t0
    ttft = [times[i][0] - arrivals[i] for i in times]
    itl = [b - a for ts in times.values() for a, b in itertools.pairwise(ts)]
    e2e = [times[i][-1] - arrivals[i] for i in times]
    return {"outputs": outputs, "ttft": ttft, "itl": itl, "e2e": e2e, "wall": wall,
            "tokens": sum(len(o) for o in outputs.values()), "steps": engine.num_steps}


def pct(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, round(p / 100 * (len(xs) - 1)))]


def summarize(r: dict) -> dict:
    ms = 1000
    return {"ttft_p50_ms": round(pct(r["ttft"], 50) * ms, 1),
            "ttft_p99_ms": round(pct(r["ttft"], 99) * ms, 1),
            "itl_p50_ms": round(pct(r["itl"], 50) * ms, 2),
            "itl_p99_ms": round(pct(r["itl"], 99) * ms, 2),
            "e2e_mean_s": round(statistics.mean(r["e2e"]), 3),
            "tok_per_s": round(r["tokens"] / r["wall"], 1), "steps": r["steps"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", type=int, default=64)
    ap.add_argument("--rates", type=float, nargs="+", default=[4, 8, 16],
                    help="mean arrival rates to test, requests per second")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--repeats", type=int, default=3, help="report the median-TTFT-p50 run")
    ap.add_argument("--out", default=str(ROOT / "assets" / "online.json"))
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    model, tok, meta = load(str(ROOT / "models" / "tiny-shakespeare.pt"))
    text = (ROOT / "data" / "tinyshakespeare.txt").read_text()
    reqs = make_requests(text, tok, a.requests, a.seed)
    ref = serve_continuous(model, reqs, max_num_seqs=a.batch, num_blocks=1024).outputs
    print(f"{a.requests} requests, {sum(n for _, n in reqs)} output tokens, "
          f"{torch.get_num_threads()} CPU threads, seed {a.seed}, median of {a.repeats}")
    print("| rate (req/s) | policy | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | "
          "mean e2e | tokens/sec |")
    print("|---|---|---|---|---|---|---|---|")
    rows = []
    for rate in a.rates:
        arrivals = poisson_arrivals(a.requests, rate, a.seed)
        for name, seqs in (("one at a time", 1), (f"continuous, batch {a.batch}", a.batch)):
            runs = []
            for _ in range(a.repeats):
                r = replay(model, reqs, arrivals, seqs)
                assert r["outputs"] == ref, "online outputs differ from serve_continuous"
                runs.append(summarize(r))
            s = sorted(runs, key=lambda x: x["ttft_p50_ms"])[len(runs) // 2]
            rows.append({"rate": rate, "policy": name, **s})
            print(f"| {rate:g} | {name} | {s['ttft_p50_ms']:.1f} ms | {s['ttft_p99_ms']:.1f} ms"
                  f" | {s['itl_p50_ms']:.2f} ms | {s['itl_p99_ms']:.2f} ms | "
                  f"{s['e2e_mean_s']:.3f} s | {s['tok_per_s']:,.0f} |")
    out = {"requests": a.requests, "batch": a.batch, "threads": torch.get_num_threads(),
           "seed": a.seed, "repeats": a.repeats, "model": {"params": model.num_params(), **meta},
           "rows": rows}
    Path(a.out).write_text(json.dumps(out, indent=2) + "\n")
    print("outputs identical to serve_continuous in every run")


if __name__ == "__main__":
    main()
