"""Time per-request top-p sampling on a Qwen-sized vocabulary, with and without the top-k
shortcut in `nanoinfer.sampling._top_p`.

    python scripts/bench_sampling.py

Logits are synthetic: N(0, 1) * scale over 151,936 tokens. scale=4 is peaked (the top 512 tokens
hold >= top_p of the mass, the shortcut applies); scale=1 is flat (the shortcut falls back to
the full sort, so it shows the fallback's overhead). Median of 5 runs of 10 calls.
"""

from __future__ import annotations

import time

import torch

from nanoinfer import sampling
from nanoinfer.sampling import SamplingParams, sample_rows

VOCAB, TOP_P, TEMP = 151_936, 0.9, 0.8


def _median_ms(fn, reps: int = 10) -> float:
    fn()
    runs = []
    for _ in range(5):
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        runs.append((time.perf_counter() - t0) / reps)
    return sorted(runs)[2] * 1e3


def main() -> None:
    torch.manual_seed(0)
    print(f"torch {torch.__version__}, {torch.get_num_threads()} threads, vocab {VOCAB}, "
          f"temperature {TEMP}, top_p {TOP_P}")
    print("scale  batch  full sort (ms)  shortcut (ms)  speedup")
    guess = sampling._NUCLEUS_GUESS
    for scale in (4.0, 1.0):
        for batch in (1, 8):
            logits = torch.randn(batch, VOCAB) * scale
            params, gens = [SamplingParams(TEMP, top_p=TOP_P)] * batch, [None] * batch
            g = torch.Generator().manual_seed(0)

            def run(logits=logits, params=params, gens=gens, g=g):
                return sample_rows(logits, params, gens, g)

            sampling._NUCLEUS_GUESS = VOCAB + 1  # disables the shortcut
            before = _median_ms(run)
            sampling._NUCLEUS_GUESS = guess
            after = _median_ms(run)
            print(f"{scale:5.1f}  {batch:5d}  {before:14.2f}  {after:13.2f}  {before / after:6.2f}x")


if __name__ == "__main__":
    main()
