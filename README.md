# nano-infer

![ci](https://github.com/suryaj13/nano-infer/actions/workflows/ci.yml/badge.svg)

**A small LLM inference engine, built from scratch to understand vLLM from the inside.** I'm building it in layers: the scheduler and paged KV cache bookkeeping first (pure Python, fully tested), then a PyTorch model runner, then custom CUDA kernels.

## results so far

Simulated workload: 500 requests, prompts 16–512 tokens, long-tailed outputs (mean ~120 tokens), batch size 32.

| policy | forward passes | tokens / pass | avg batch fill | preemptions |
|---|---|---|---|---|
| static batching | 7765 | 7.69 | 23.9% | 0 |
| **continuous batching** | **2891** | **20.65** | **75.1%** | 0 |
| continuous, KV cache squeezed to 400 blocks | 4477 | 13.34 | 44.9% | 200 |

**2.69x fewer forward passes** with continuous batching. Under memory pressure it degrades gracefully: it preempts and recomputes instead of crashing, and still comes out 1.73x ahead.

```bash
python -m nanoinfer.simulate --requests 500 --num-blocks 400
```

## how it works

```
requests ─> Scheduler ──prefill or decode batch──> (model runner) ──next tokens──> Scheduler.update
                │                                                          │
                └── BlockManager: block tables, logical -> physical KV slots ┘
```

- **`block_manager.py`**: KV memory is split into fixed blocks. Each sequence gets a block table, and grabs a new block only when a token crosses a block boundary. No max-length reservation means almost no fragmentation.
- **`scheduler.py`**: prefill-first continuous batching. Finished sequences leave every step. When decode runs out of blocks, the newest sequence gets preempted and requeued for recompute.
- **`simulate.py`**: a model-free comparison against static batching.

## roadmap

- [x] paged KV block manager
- [x] continuous batching scheduler with preemption
- [x] static vs continuous simulator
- [ ] PyTorch model runner (Qwen2.5-0.5B), tokens/sec vs HF `generate`
- [ ] paged attention kernel (Triton first, then CUDA)
- [ ] prefix caching with ref-counted shared blocks
- [ ] chunked prefill to stop long prompts from stalling decode
- [ ] CUDA graphs for decode

MIT licensed.
