"""Real serving benchmark: the trained GPT, real forward passes, wall-clock tokens/sec.

Same requests through three policies:
  - one at a time (no batching)
  - static batching (HF-generate style: a batch runs until its longest request finishes)
  - continuous batching on the paged KV cache (Scheduler + BlockManager + ModelRunner)

    python scripts/bench_serving.py --requests 64 --batch 16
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
from nanoinfer.model_runner import serve_continuous, serve_static


def make_requests(text: str, tok, n: int, seed: int = 0) -> list[tuple[list[int], int]]:
    rng = random.Random(seed)
    reqs = []
    for _ in range(n):
        plen = rng.randint(16, 96)
        start = rng.randrange(len(text) - plen)
        out = min(int(rng.expovariate(1 / 60)) + 4, 256 - plen)  # long-tailed outputs
        reqs.append((tok.encode(text[start: start + plen]), out))
    return reqs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", type=int, default=64)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--repeats", type=int, default=5, help="report the median wall-clock run")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    model, tok, meta = load(str(ROOT / "models" / "tiny-shakespeare.pt"))
    text = (ROOT / "data" / "tinyshakespeare.txt").read_text()
    reqs = make_requests(text, tok, a.requests)
    total = sum(n for _, n in reqs)
    print(f"{a.requests} requests, {total} output tokens, batch {a.batch}, "
          f"{torch.get_num_threads()} CPU threads")

    def median(run):
        runs = sorted((run() for _ in range(a.repeats)), key=lambda s: s.seconds)
        return runs[len(runs) // 2]

    one = median(lambda: serve_continuous(model, reqs, max_num_seqs=1, num_blocks=64))
    one.policy = "one request at a time"
    static = median(lambda: serve_static(model, reqs, batch_size=a.batch))
    cont = median(lambda: serve_continuous(model, reqs, max_num_seqs=a.batch, num_blocks=1024))

    rows = []
    for s in (one, static, cont):
        rows.append({"policy": s.policy, "tokens": s.tokens, "seconds": round(s.seconds, 2),
                     "tok_per_s": round(s.tok_per_s, 1), "forward_passes": s.forward_passes,
                     "preemptions": s.preemptions})
        print(f"| {s.policy:<34} | {s.tokens:6d} tok | {s.seconds:7.2f} s | "
              f"{s.tok_per_s:7.1f} tok/s | {s.forward_passes:5d} passes |")
    assert one.outputs == static.outputs == cont.outputs, "policies disagree on outputs"
    out = {"requests": a.requests, "batch": a.batch, "threads": torch.get_num_threads(),
           "repeats": a.repeats, "hardware": "2-core cloud CPU, PyTorch, no GPU",
           "model": {"params": model.num_params(), **meta}, "rows": rows,
           "speedup_vs_static": round(cont.tok_per_s / static.tok_per_s, 2),
           "speedup_vs_one": round(cont.tok_per_s / one.tok_per_s, 2)}
    (ROOT / "assets").mkdir(exist_ok=True)
    (ROOT / "assets" / "serving.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"continuous: {out['speedup_vs_static']}x static, {out['speedup_vs_one']}x one-at-a-time;"
          " all three produced identical outputs")


if __name__ == "__main__":
    main()
