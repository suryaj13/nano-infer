![nano-infer](assets/banner.png)

![ci](https://github.com/suryaj13/nano-infer/actions/workflows/ci.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)
![license](https://img.shields.io/badge/license-MIT-3fb950)

### ▶ [try it live: watch the scheduler serve 500 requests in your browser](https://suryaj13.github.io/nano-infer/)

**A small LLM inference engine, built from scratch to understand vLLM from the inside.** I'm building it in layers: the scheduler and paged KV cache bookkeeping first (pure Python, fully tested), then a PyTorch model runner, then custom CUDA kernels.

## results so far

Simulated workload: 500 requests, prompts 16–512 tokens, long-tailed outputs (mean ~120 tokens), batch size 32.

| policy | forward passes | tokens / pass | avg batch fill | preemptions |
|---|---|---|---|---|
| static batching | 7765 | 7.69 | 23.9% | 0 |
| **continuous batching** | **2891** | **20.65** | **75.1%** | 0 |
| continuous, KV cache squeezed to 400 blocks | 4477 | 13.34 | 44.9% | 200 |

![forward passes](assets/forward_passes.png)

**2.69x fewer forward passes** with continuous batching. Under memory pressure it degrades gracefully: it preempts and recomputes instead of crashing, and still comes out 1.73x ahead.

```bash
python -m nanoinfer.simulate --requests 500 --num-blocks 400
```

### why: static batching wastes the batch

Static batching holds a whole group until its *longest* request finishes, so the batch drains to 1–2 sequences while everyone waits. Continuous batching refills a slot the moment a request finishes, so it stays near full.

![batch fill](assets/batch_fill.png)

### the paged KV cache, live

Every square is a 16-token KV block, and each color is one sequence. Blocks get handed out as sequences grow and returned the moment one finishes, so there's no per-request max-length reservation. This is the real `BlockManager` state on every pass of the 400-block run.

<p align="center"><img src="assets/kv_cache.gif" width="420" alt="paged KV cache animation"></p>

### under memory pressure

Squeeze the cache to 400 blocks and it averages ~97% block utilization until the queue drains. When decode can't get a block, the scheduler preempts the newest sequence and recomputes it later, so it never crashes.

![kv pressure](assets/kv_pressure.png)

## how it works

```mermaid
flowchart LR
    R[incoming requests] --> W[(waiting queue)]
    W -->|admit if blocks free| S{Scheduler}
    S -->|prefill batch| M[model runner]
    S -->|decode batch| M
    M -->|next tokens| U[Scheduler.update]
    U -->|finished: free blocks| B[(BlockManager<br/>block tables)]
    U -->|still running| S
    S -->|out of blocks: preempt newest| W
    B <-->|allocate / append_slot| S
```

- **`block_manager.py`**: KV memory is split into fixed blocks. Each sequence gets a block table, and grabs a new block only when a token crosses a block boundary. No max-length reservation means almost no fragmentation.
- **`scheduler.py`**: prefill-first continuous batching. Finished sequences leave every step. When decode runs out of blocks, the newest sequence gets preempted and requeued for recompute.
- **`simulate.py`**: a model-free comparison against static batching.
- **`docs/`**: the [live simulator](https://suryaj13.github.io/nano-infer/), a line-for-line JS port of the scheduler. `tests/test_web_parity.py` checks that it reproduces the Python numbers exactly.

## roadmap

- [x] paged KV block manager
- [x] continuous batching scheduler with preemption
- [x] static vs continuous simulator
- [ ] PyTorch model runner (Qwen2.5-0.5B), tokens/sec vs HF `generate`
- [ ] paged attention kernel (Triton first, then CUDA)
- [ ] prefix caching with ref-counted shared blocks
- [ ] chunked prefill to stop long prompts from stalling decode
- [ ] CUDA graphs for decode

Every figure here is regenerated from real simulator runs: `pip install -e ".[viz]" && python scripts/make_figures.py`.

MIT licensed.
