"""Chunked prefill benchmark: do long prompts stall everyone else's decode?

Mixed traffic on the trained TinyShakespeare GPT: most requests are short chat-style prompts
with long outputs (people watching tokens stream), and some are long "paste a document"
prompts with short outputs. All requests arrive at t=0. The same requests go through
continuous batching with prefill-first scheduling and with chunked prefill, and we compare
inter-token latency (ITL: the gap between consecutive tokens of one request), time to first
token (TTFT) and throughput. Outputs must be identical.

    python scripts/bench_chunked_prefill.py --requests 64 --batch 16 --budgets 64 128
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nanoinfer.model import load
from nanoinfer.model_runner import ServeStats, serve_continuous


def make_requests(text: str, tok, n: int, ctx: int, long_frac: float,
                  seed: int = 0) -> list[tuple[list[int], int]]:
    rng = random.Random(seed)
    reqs = []
    for _ in range(n):
        if rng.random() < long_frac:  # long prompt, short answer
            plen, out = rng.randint(160, 200), rng.randint(4, 16)
        else:  # short prompt, long streamed answer
            plen = rng.randint(16, 48)
            out = min(int(rng.expovariate(1 / 60)) + 8, ctx - plen)
        start = rng.randrange(len(text) - plen)
        reqs.append((tok.encode(text[start: start + plen]), out))
    return reqs


def pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def summary(name: str, s: ServeStats) -> dict:
    return {"policy": name, "tok_per_s": round(s.tok_per_s, 1), "seconds": round(s.seconds, 3),
            "forward_passes": s.forward_passes, "decode_stalls": s.decode_stalls,
            "itl_p50_ms": round(1e3 * statistics.median(s.itl), 2),
            "itl_p99_ms": round(1e3 * pct(s.itl, 0.99), 2),
            "itl_max_ms": round(1e3 * max(s.itl), 2),
            "ttft_mean_ms": round(1e3 * statistics.mean(s.ttft), 1),
            "ttft_p99_ms": round(1e3 * pct(s.ttft, 0.99), 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", type=int, default=64)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--budgets", type=int, nargs="+", default=[64, 128],
                    help="max_num_batched_tokens per step; one chunked run per value")
    ap.add_argument("--long-frac", type=float, default=0.25)
    ap.add_argument("--repeats", type=int, default=5, help="report the median wall-clock run")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    model, tok, _ = load(str(ROOT / "models" / "tiny-shakespeare.pt"))
    text = (ROOT / "data" / "tinyshakespeare.txt").read_text()
    reqs = make_requests(text, tok, a.requests, model.cfg.block_size, a.long_frac, a.seed)
    n_long = sum(len(p) >= 160 for p, _ in reqs)
    print(f"{a.requests} requests ({n_long} long prompts), "
          f"{sum(len(p) for p, _ in reqs)} prompt tokens, {sum(n for _, n in reqs)} output "
          f"tokens, batch {a.batch}, {torch.get_num_threads()} CPU threads")

    def median(**kw) -> ServeStats:
        runs = sorted((serve_continuous(model, reqs, max_num_seqs=a.batch, num_blocks=1024, **kw)
                       for _ in range(a.repeats)), key=lambda s: s.seconds)
        return runs[len(runs) // 2]

    base = median()
    rows = [summary("prefill-first", base)]
    for budget in a.budgets:
        chunk = median(enable_chunked_prefill=True, max_num_batched_tokens=budget)
        assert base.outputs == chunk.outputs, "chunked prefill changed the outputs"
        rows.append(summary(f"chunked prefill, budget {budget}", chunk))
    for r in rows:
        print(f"| {r['policy']:<27} | {r['tok_per_s']:7.1f} tok/s | ITL p50 {r['itl_p50_ms']:6.2f}"
              f" p99 {r['itl_p99_ms']:6.2f} max {r['itl_max_ms']:6.2f} ms | TTFT mean "
              f"{r['ttft_mean_ms']:7.1f} p99 {r['ttft_p99_ms']:7.1f} ms | "
              f"{r['forward_passes']} steps | {r['decode_stalls']} stalls |")
    out = {"requests": a.requests, "long_prompts": n_long, "batch": a.batch,
           "budgets": a.budgets, "seed": a.seed, "repeats": a.repeats,
           "threads": torch.get_num_threads(), "hardware": "cloud CPU, PyTorch, no GPU",
           "rows": rows}
    (ROOT / "assets").mkdir(exist_ok=True)
    (ROOT / "assets" / "chunked_prefill.json").write_text(json.dumps(out, indent=2) + "\n")
    print("identical outputs")


if __name__ == "__main__":
    main()
