"""Prefix caching benchmark: many requests that share one long "system prompt".

Same requests through continuous batching with and without prefix caching, on the trained
TinyShakespeare GPT. Reports prefill tokens actually computed, cache hit rate and wall-clock
throughput, and asserts both runs produce identical tokens.

    python scripts/bench_prefix_cache.py --requests 64 --batch 16
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nanoinfer.model import load
from nanoinfer.model_runner import serve_continuous


def make_requests(text: str, tok, n: int, system_len: int, ctx: int,
                  seed: int = 0) -> list[tuple[list[int], int]]:
    rng = random.Random(seed)
    s0 = rng.randrange(len(text) - system_len)
    system = tok.encode(text[s0: s0 + system_len])
    reqs = []
    for _ in range(n):
        ulen = rng.randint(8, 40)
        u0 = rng.randrange(len(text) - ulen)
        prompt = system + tok.encode(text[u0: u0 + ulen])
        out = min(int(rng.expovariate(1 / 24)) + 4, ctx - len(prompt))
        reqs.append((prompt, out))
    return reqs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", type=int, default=64)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--system-len", type=int, default=160, help="shared prefix, in characters")
    ap.add_argument("--repeats", type=int, default=5, help="report the median wall-clock run")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    model, tok, _ = load(str(ROOT / "models" / "tiny-shakespeare.pt"))
    text = (ROOT / "data" / "tinyshakespeare.txt").read_text()
    reqs = make_requests(text, tok, a.requests, a.system_len, model.cfg.block_size, a.seed)
    prompt_tokens = sum(len(p) for p, _ in reqs)
    print(f"{a.requests} requests, {a.system_len}-token shared prefix, {prompt_tokens} prompt "
          f"tokens, {sum(n for _, n in reqs)} output tokens, batch {a.batch}, "
          f"{torch.get_num_threads()} CPU threads")

    def median(**kw):
        runs = sorted((serve_continuous(model, reqs, max_num_seqs=a.batch, num_blocks=1024, **kw)
                       for _ in range(a.repeats)), key=lambda s: s.seconds)
        return runs[len(runs) // 2]

    off = median()
    on = median(enable_prefix_caching=True)
    assert off.outputs == on.outputs, "prefix caching changed the outputs"
    rows = []
    for name, s in (("no prefix cache", off), ("prefix cache", on)):
        rows.append({"policy": name, "prefill_tokens": s.prefill_tokens,
                     "hit_rate": round(s.prefix_hit_rate, 3), "seconds": round(s.seconds, 3),
                     "tok_per_s": round(s.tok_per_s, 1), "forward_passes": s.forward_passes})
        print(f"| {name:<16} | {s.prefill_tokens:6d} prefill tok | hit {s.prefix_hit_rate:5.1%} "
              f"| {s.seconds:6.2f} s | {s.tok_per_s:7.1f} tok/s |")
    out = {"requests": a.requests, "batch": a.batch, "system_len": a.system_len,
           "seed": a.seed, "repeats": a.repeats, "threads": torch.get_num_threads(),
           "prompt_tokens": prompt_tokens, "hardware": "cloud CPU, PyTorch, no GPU",
           "rows": rows,
           "prefill_reduction": round(off.prefill_tokens / on.prefill_tokens, 2),
           "speedup": round(on.tok_per_s / off.tok_per_s, 2)}
    (ROOT / "assets").mkdir(exist_ok=True)
    (ROOT / "assets" / "prefix_cache.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"prefix cache: {out['prefill_reduction']}x fewer prefill tokens, "
          f"{out['speedup']}x tokens/sec; identical outputs")


if __name__ == "__main__":
    main()
