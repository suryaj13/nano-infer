"""Model-free simulation: how many forward passes does each batching policy need?

Each step = one forward pass. Static batching groups requests and runs until the *longest*
request in the group finishes, so short requests sit idle in their slot. Continuous batching
swaps finished requests out every step.

    python -m nanoinfer.simulate --requests 500
"""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass

from .block_manager import BlockManager
from .scheduler import Scheduler
from .sequence import Sequence


@dataclass
class SimResult:
    policy: str
    steps: int
    tokens_generated: int
    avg_batch_fill: float  # useful decode slots / max_num_seqs, averaged over decode steps
    preemptions: int = 0

    def row(self) -> str:
        return (f"| {self.policy} | {self.steps} | {self.tokens_generated / self.steps:.2f} "
                f"| {self.avg_batch_fill:.1%} | {self.preemptions} |")


HEADER = ("| policy | forward passes | tokens / pass | avg batch fill | preemptions |\n"
          "|---|---|---|---|---|")


def workload(n: int, seed: int = 0) -> list[tuple[int, int]]:
    """(prompt_len, output_len) pairs; output lengths are long-tailed like real chat traffic."""
    rng = random.Random(seed)
    return [(rng.randint(16, 512), min(int(rng.expovariate(1 / 120)) + 1, 1024)) for _ in range(n)]


def run_static(reqs: list[tuple[int, int]], max_num_seqs: int) -> SimResult:
    steps = tokens = 0
    fill = []
    for i in range(0, len(reqs), max_num_seqs):
        group = reqs[i : i + max_num_seqs]
        longest = max(out for _, out in group)
        steps += 1 + (longest - 1)  # one prefill pass, then decode until the longest finishes
        tokens += sum(out for _, out in group)
        for t in range(1, longest):
            fill.append(sum(out > t for _, out in group) / max_num_seqs)
    return SimResult("static batching", steps, tokens, sum(fill) / max(len(fill), 1))


def run_continuous(reqs: list[tuple[int, int]], max_num_seqs: int, num_blocks: int,
                   block_size: int = 16) -> SimResult:
    sched = Scheduler(BlockManager(num_blocks, block_size), max_num_seqs=max_num_seqs,
                      max_prefill_tokens=8192)
    for p, o in reqs:
        sched.add(Sequence(prompt=[0] * p, max_new_tokens=o))
    steps = tokens = 0
    fill = []
    while sched.has_work:
        batch = sched.schedule()
        if not batch.seqs:
            raise RuntimeError("scheduler stalled")
        steps += 1
        if batch.decode:
            fill.append(len(batch.decode) / max_num_seqs)
        tokens += len(batch.seqs)
        sched.update(batch, [1] * len(batch.seqs))
    return SimResult("continuous batching", steps, tokens, sum(fill) / max(len(fill), 1),
                     sched.num_preemptions)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="nanoinfer-sim")
    ap.add_argument("--requests", type=int, default=500)
    ap.add_argument("--max-num-seqs", type=int, default=32)
    ap.add_argument("--num-blocks", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    reqs = workload(a.requests, a.seed)
    static = run_static(reqs, a.max_num_seqs)
    cont = run_continuous(reqs, a.max_num_seqs, a.num_blocks)
    print(HEADER)
    print(static.row())
    print(cont.row())
    print(f"\ncontinuous batching: {static.steps / cont.steps:.2f}x fewer forward passes")


if __name__ == "__main__":
    main()
