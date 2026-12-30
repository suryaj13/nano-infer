"""Speculative decoding inside continuous batching: does batching rescue it on CPU?

One request at a time, speculation loses on CPU (README, `bench_speculative.py`): verifying
k+1 tokens costs much more than one decode step, and the draft's per-call overhead is large
next to a 0.8M-parameter target. Batching amortises per-call overhead over many sequences, so
this runs the same requests through `serve_continuous` (target alone) and `serve_speculative`
at several batch sizes. Greedy outputs are checked token-for-token against the plain run
before any number prints.

    python scripts/bench_spec_serving.py --requests 32 --tokens 128 --batch 1 8 32 --ks 1 2 4
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from bench_speculative import make_prompts

from nanoinfer.model import load
from nanoinfer.model_runner import serve_continuous
from nanoinfer.speculative import layer_skip_draft, serve_speculative


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", type=int, default=32)
    ap.add_argument("--tokens", type=int, default=128)
    ap.add_argument("--batch", type=int, nargs="+", default=[1, 8, 32], help="max_num_seqs")
    ap.add_argument("--drafts", nargs="+", default=["trained"],
                    help="layer-skip draft depths (the target has 4 layers), or 'trained'")
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--repeats", type=int, default=3, help="report the median wall-clock run")
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    model, tok, _ = load(str(ROOT / "models" / "tiny-shakespeare.pt"))
    text = (ROOT / "data" / "tinyshakespeare.txt").read_text()
    reqs = [(p, a.tokens) for p in make_prompts(text, tok, a.requests)]
    blocks = a.requests * (-(-(64 + a.tokens + max(a.ks)) // 16)) + 16
    print(f"{a.requests} requests x {a.tokens} tokens, greedy, seed 0, "
          f"{torch.get_num_threads()} CPU threads, median of {a.repeats}")

    def timed(fn, *args, **kw):
        runs = []
        for _ in range(a.repeats):
            t0 = time.perf_counter()
            st = fn(*args, **kw)
            runs.append((time.perf_counter() - t0, st))
        return statistics.median(r[0] for r in runs), runs[0][1]

    print("\n| batch | draft | k | acceptance | tokens / decode step | tokens/sec | vs plain |")
    print("|---|---|---|---|---|---|---|")
    for b in a.batch:
        base_s, ref = timed(serve_continuous, model, reqs, max_num_seqs=b,
                            num_blocks=blocks)
        total = ref.tokens
        print(f"| {b} | none (plain) | - | - | 1.00 | {total / base_s:,.0f} | 1.00x |")
        for name in a.drafts:
            if name == "trained":
                draft = load(str(ROOT / "models" / "tiny-shakespeare-draft.pt"))[0]
                label = "trained 1-layer GPT"
            else:
                draft, label = layer_skip_draft(model, int(name)), f"first {name} of 4 layers"
            for k in a.ks:
                sec, st = timed(serve_speculative, model, draft, reqs, k=k,
                                max_num_seqs=b, num_blocks=blocks)
                if st.outputs != ref.outputs:
                    raise SystemExit(f"output mismatch: batch {b}, draft {name}, k {k}")
                print(f"| {b} | {label} | {k} | {st.acceptance_rate:.1%} "
                      f"| {st.tokens_per_decode_row:.2f} | {total / sec:,.0f} "
                      f"| {base_s / sec:.2f}x |")


if __name__ == "__main__":
    main()
