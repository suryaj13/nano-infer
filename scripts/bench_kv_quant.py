"""int8 KV cache vs full precision on the trained GPT: memory, quality, and throughput.

    python scripts/bench_kv_quant.py

Four measurements, all on the same model and inputs:
  1. bytes per cached token (this model in fp32, and Qwen2.5-0.5B's shape in bf16, built on the
     meta device, so nothing is downloaded or allocated)
  2. quality: validation loss (nats/char) with every attention read going through the cache,
     in 32-token prefill chunks over 256-token windows of the held-out 10% of tinyshakespeare
  3. greedy agreement: the bench_serving requests, served fp32 and int8; how many outputs are
     identical, and how many tokens match before the first difference
  4. a fixed KV memory budget: the blocks that fit in fp32 vs int8, the same requests served
     through each, preemptions and wall-clock tokens/sec (median of --repeats runs)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from bench_serving import make_requests

from nanoinfer import BlockManager
from nanoinfer.model import load
from nanoinfer.model_runner import ModelRunner, PagedKVCache, serve_continuous
from nanoinfer.qwen2 import Qwen2, Qwen2Config
from nanoinfer.sequence import Sequence

KINDS = {"fp32": None, "int8": "int8"}


def val_loss(model, ids: list[int], kv_dtype, windows: int, ctx: int = 256,
             chunk: int = 32) -> float:
    total, count = 0.0, 0
    stride = (len(ids) - ctx - 1) // windows
    for w in range(windows):
        toks = ids[w * stride: w * stride + ctx + 1]
        bm = BlockManager(ctx // 16 + 1, 16)
        runner = ModelRunner(model, PagedKVCache(model, bm, kv_dtype=kv_dtype))
        seq = Sequence(prompt=toks[:-1], max_new_tokens=1)
        bm.allocate(seq)
        logits = torch.cat([runner.prefill(seq, s, s + chunk, all_logits=True)
                            for s in range(0, ctx, chunk)])
        total += F.cross_entropy(logits, torch.tensor(toks[1:]), reduction="sum").item()
        count += ctx
    return total / count


def agreement(a: dict, b: dict) -> tuple[int, float]:
    same = sum(a[i] == b[i] for i in a)
    prefix = []
    for i, out in a.items():
        n = next((j for j, (x, y) in enumerate(zip(out, b[i], strict=True)) if x != y),
                 len(out))
        prefix.append(n / len(out))
    return same, sum(prefix) / len(prefix)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", type=int, default=64)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--windows", type=int, default=64, help="held-out windows for the loss")
    ap.add_argument("--budget-kib", type=int, default=4096,
                    help="KV memory budget for measurement 4")
    ap.add_argument("--repeats", type=int, default=3)
    a = ap.parse_args()
    torch.manual_seed(0)
    model, tok, meta = load(str(ROOT / "models" / "tiny-shakespeare.pt"))
    text = (ROOT / "data" / "tinyshakespeare.txt").read_text()
    out: dict = {"threads": torch.get_num_threads(), "hardware": "cloud CPU, PyTorch, no GPU",
                 "model": {"params": model.num_params(), **meta}}

    # 1. memory
    bm = BlockManager(1, 16)
    with torch.device("meta"):
        qwen = Qwen2(Qwen2Config()).to(torch.bfloat16)
    mem = {}
    for name, m in (("tiny_gpt_fp32", model), ("qwen2.5_0.5b_bf16", qwen)):
        mem[name] = {k: PagedKVCache(m, bm, kv_dtype=v).bytes_per_token
                     for k, v in KINDS.items()}
        mem[name]["ratio"] = round(mem[name]["fp32"] / mem[name]["int8"], 2)
    # name the full-precision column by what it is for the bf16 model
    mem["qwen2.5_0.5b_bf16"]["bf16"] = mem["qwen2.5_0.5b_bf16"].pop("fp32")
    out["bytes_per_token"] = mem
    print("bytes/token:", json.dumps(mem))

    # 2. quality
    ids = tok.encode(text)
    held_out = ids[int(0.9 * len(ids)):]
    losses = {k: round(val_loss(model, held_out, v, a.windows), 5) for k, v in KINDS.items()}
    out["val_loss"] = {**losses, "windows": a.windows, "ctx": 256, "chunk": 32,
                       "delta": round(losses["int8"] - losses["fp32"], 5),
                       "ppl_ratio": round(math.exp(losses["int8"] - losses["fp32"]), 5)}
    print("val loss (nats/char):", json.dumps(out["val_loss"]))

    # 3. greedy agreement, plenty of memory
    reqs = make_requests(text, tok, a.requests)
    full = {k: serve_continuous(model, reqs, max_num_seqs=a.batch, num_blocks=1024,
                                kv_dtype=v) for k, v in KINDS.items()}
    same, prefix = agreement(full["fp32"].outputs, full["int8"].outputs)
    out["greedy"] = {"requests": a.requests, "identical_outputs": same,
                     "mean_matching_prefix": round(prefix, 4),
                     "output_tokens": full["fp32"].tokens}
    print("greedy:", json.dumps(out["greedy"]))

    # 4. fixed memory budget
    budget = a.budget_kib * 1024
    rows = []
    for k, v in KINDS.items():
        per_block = mem["tiny_gpt_fp32"][k] * 16
        blocks = budget // per_block
        runs = sorted((serve_continuous(model, reqs, max_num_seqs=a.batch, num_blocks=blocks,
                                        kv_dtype=v) for _ in range(a.repeats)),
                      key=lambda s: s.seconds)
        s = runs[len(runs) // 2]
        rows.append({"kv": k, "blocks": blocks, "tokens_capacity": blocks * 16,
                     "preemptions": s.preemptions, "prefill_tokens": s.prefill_tokens,
                     "seconds": round(s.seconds, 2), "tok_per_s": round(s.tok_per_s, 1)})
        print(f"| {k} | {blocks:4d} blocks | {s.preemptions:3d} preemptions | "
              f"{s.prefill_tokens:6d} prefill tok | {s.seconds:6.2f} s | "
              f"{s.tok_per_s:7.1f} tok/s |")
    # and the cost of dequantizing, with memory to spare
    ample = []
    for k, v in KINDS.items():
        runs = sorted((serve_continuous(model, reqs, max_num_seqs=a.batch, num_blocks=1024,
                                        kv_dtype=v) for _ in range(a.repeats)),
                      key=lambda s: s.seconds)
        s = runs[len(runs) // 2]
        ample.append({"kv": k, "seconds": round(s.seconds, 2), "tok_per_s": round(s.tok_per_s, 1),
                      "preemptions": s.preemptions})
        print(f"| ample memory | {k} | {s.seconds:6.2f} s | {s.tok_per_s:7.1f} tok/s |")
    out["fixed_budget"] = {"budget_kib": a.budget_kib, "requests": a.requests,
                           "max_num_seqs": a.batch, "repeats": a.repeats, "rows": rows}
    out["ample_memory"] = {"num_blocks": 1024, "rows": ample}
    (ROOT / "assets" / "kv_quant.json").write_text(json.dumps(out, indent=2) + "\n")
    print("wrote assets/kv_quant.json")


if __name__ == "__main__":
    main()
