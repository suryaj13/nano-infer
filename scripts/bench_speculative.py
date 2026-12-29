"""Speculative decoding benchmark: the trained GPT as target, two kinds of draft.

Drafts: the target's own first layers (`layer_skip_draft`, no training), and a separately
trained 1-layer GPT (models/tiny-shakespeare-draft.pt, made with
`scripts/train_tiny.py --steps 2000 --n-layer 1 --n-head 2 --n-embd 64 --out ...`).

For each draft depth and guess count k, generates the same requests one at a time and reports
acceptance rate, tokens per target pass and wall-clock tokens/sec, next to plain greedy decoding
on the paged KV cache (k=0 row). Every speculative output is checked token-for-token against
the plain run before any number is printed.

    python scripts/bench_speculative.py --requests 8 --tokens 128 --drafts 3 trained --ks 2 4 8
"""

from __future__ import annotations

import argparse
import random
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nanoinfer.model import load
from nanoinfer.model_runner import serve_continuous
from nanoinfer.speculative import generate_speculative, layer_skip_draft


def make_prompts(text: str, tok, n: int, seed: int = 0) -> list[list[int]]:
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        plen = rng.randint(16, 64)
        start = rng.randrange(len(text) - plen)
        out.append(tok.encode(text[start: start + plen]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", type=int, default=16)
    ap.add_argument("--tokens", type=int, default=128)
    ap.add_argument("--drafts", nargs="+", default=["1", "2", "3", "trained"],
                    help="layer-skip draft depths (the target has 4 layers), or 'trained'")
    ap.add_argument("--ks", type=int, nargs="+", default=[2, 4, 8])
    ap.add_argument("--repeats", type=int, default=3, help="report the median wall-clock run")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=0.0,
                    help="> 0 samples instead (outputs then differ run to run, so the token check "
                         "is skipped; tests/test_speculative.py checks the distribution)")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    model, tok, _ = load(str(ROOT / "models" / "tiny-shakespeare.pt"))
    text = (ROOT / "data" / "tinyshakespeare.txt").read_text()
    prompts = make_prompts(text, tok, a.requests)
    total = a.requests * a.tokens
    mode = f"sampled at temperature {a.temperature:g}" if a.temperature > 0 else "greedy"
    print(f"{a.requests} requests x {a.tokens} tokens, one at a time, {mode}, "
          f"{torch.get_num_threads()} CPU threads, median of {a.repeats}")

    def plain():
        t0 = time.perf_counter()
        s = serve_continuous(model, [(p, a.tokens) for p in prompts], max_num_seqs=1,
                             num_blocks=64, temperature=a.temperature)
        return time.perf_counter() - t0, s.outputs

    runs = [plain() for _ in range(a.repeats)]
    base_s = statistics.median(r[0] for r in runs)
    ref = runs[0][1]
    print("\n| draft | k | acceptance | tokens / target pass | tokens/sec | vs plain |")
    print("|---|---|---|---|---|---|")
    print(f"| none (plain decoding) | - | - | 1.00 | {total / base_s:,.0f} | 1.00x |")
    for name in a.drafts:
        if name == "trained":
            draft = load(str(ROOT / "models" / "tiny-shakespeare-draft.pt"))[0]
            label = f"trained 1-layer GPT ({draft.num_params() / 1e6:.2f}M)"
        else:
            draft, label = layer_skip_draft(model, int(name)), f"first {name} of 4 layers"
        for k in a.ks:
            times, prop, acc, passes = [], 0, 0, 0
            for rep in range(a.repeats):
                t0 = time.perf_counter()
                for i, p in enumerate(prompts):
                    out, st = generate_speculative(model, draft, p, a.tokens, k=k,
                                                   temperature=a.temperature, seed=i)
                    if rep == 0:
                        if a.temperature <= 0 and out != ref[i]:
                            raise SystemExit(f"output mismatch: draft {name}, k {k}, req {i}")
                        prop, acc, passes = prop + st.proposed, acc + st.accepted, \
                            passes + st.target_passes
                times.append(time.perf_counter() - t0)
            sec = statistics.median(times)
            print(f"| {label} | {k} | {acc / prop:.1%} | {total / passes:.2f} "
                  f"| {total / sec:,.0f} | {base_s / sec:.2f}x |")


if __name__ == "__main__":
    main()
