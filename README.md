![nano-infer](assets/banner.png)

![ci](https://github.com/suryaj13/nano-infer/actions/workflows/ci.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)
![license](https://img.shields.io/badge/license-MIT-3fb950)

### ▶ [try it live: static vs continuous batching, raced on a real transformer in your browser](https://suryaj13.github.io/nano-infer/)

[![the race: both policies serving the same 32 requests, one forward pass per tick each](assets/race.png)](https://suryaj13.github.io/nano-infer/)

**A small LLM inference engine, built from scratch to understand vLLM from the inside.** It has a paged KV cache, a continuous-batching scheduler with preemption, and a PyTorch model runner serving a GPT I trained myself. Custom CUDA kernels are next.

## real model, real tokens/sec

I trained a 0.8M-parameter GPT on TinyShakespeare (`scripts/train_tiny.py`, val loss 1.55) and served it through the engine. The paged KV cache lives in one tensor per layer, and attention gathers K/V through each sequence's block table. Here are the same 64 requests (4,219 output tokens) through three policies:

![real serving](assets/serving.png)

| policy | tokens/sec | forward passes |
|---|---|---|
| one request at a time | 1,262 | 4,219 |
| static batching (HF `generate` style) | 1,792 | 713 |
| **continuous batching on the paged KV cache** | **4,023** | **381** |

**2.25x the throughput of static batching, 3.19x one-at-a-time, and all three produce token-for-token identical outputs.** That's median of 5 runs on a 2-core cloud CPU, no GPU. `tests/test_model_runner.py` checks that paged decoding matches naive full recomputation exactly, including runs where the cache is so small it preempts and recomputes.

```bash
pip install -e ".[gpu,dev]"
python scripts/bench_serving.py --requests 64 --batch 16
```

**Gathers through `index_select`.** Paged attention gathers every sequence's K/V rows out of the cache on every layer of every step. `gather_rows` (model.py) does it with `index_select` on the flattened block-table index instead of advanced indexing: the same tensor, 154 µs instead of 391 µs for a [32, 190] gather out of a 6,400-row cache. Same command as above on a 2-vCPU Intel Xeon @ 2.10GHz cloud container, two runs of the script (each a median of 5) before and after, outputs identical:

| policy | before (tokens/sec) | after (tokens/sec) |
|---|---|---|
| one request at a time | 1,125 / 1,163 | 1,159 / 1,139 |
| static batching | 1,662 / 1,711 | 2,044 / 1,881 |
| continuous batching | 3,493 / 3,673 | 3,972 / 4,263 |

Batched decoding gains about 15% on average of the two runs (3,583 → 4,118 continuous, 1,687 → 1,963 static; this CPU is noisy run to run); one request at a time doesn't move, because its gathers are small. The table at the top is from an earlier machine and stays as it was measured.

**A real model caught a bug the simulator couldn't.** The first time the runner wrote K/V through the block tables, it crashed. The `BlockManager` had an off-by-one: the token sampled right after prefill never got a slot reserved. A model-free simulation only counts slots, so it never noticed, but a real model writes into them. The fix ([`block_manager.py`](src/nanoinfer/block_manager.py)) left the 2.69x headline unchanged and moved the memory-pressure run from 200 to 212 preemptions.

## scheduler simulation (500 requests)

Simulated workload: 500 requests, prompts 16–512 tokens, long-tailed outputs (mean ~120 tokens), batch size 32.

| policy | forward passes | tokens / pass | avg batch fill | preemptions |
|---|---|---|---|---|
| static batching | 7765 | 7.69 | 23.9% | 0 |
| **continuous batching** | **2891** | **20.65** | **75.1%** | 0 |
| continuous, KV cache squeezed to 400 blocks | 4482 | 13.32 | 44.9% | 212 |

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

## prefix caching

Chat traffic repeats itself: every request starts with the same system prompt. With `enable_prefix_caching=True`, every full KV block is keyed by a chained hash of (previous block's hash, this block's tokens), so a hash names the whole prefix. A new request whose leading blocks hash to cached ones points its block table at those physical blocks (ref-counted) and prefill only runs the uncached suffix, attending over the cached K/V through the block table. Blocks whose ref count hits zero keep their K/V and stay findable until memory runs out, then the least recently freed one is evicted. Shared blocks are always full, and decode only writes into a sequence's private last block, so no copy-on-write is needed.

Same trained GPT, 64 requests sharing a 160-token prefix plus an 8–40 token suffix (11,729 prompt tokens, 1,711 output tokens), continuous batching at batch 16, seed 0, median of 5 runs on a 2-thread cloud CPU:

| | prefill tokens computed | prefix hit rate | tokens/sec |
|---|---|---|---|
| no prefix cache | 11,729 | 0% | 3,115 |
| **prefix cache** | **1,649** | **85.9%** | **3,586** |

**7.11x fewer prefill tokens, identical outputs.** The wall-clock gain is only 1.15x here because this 0.8M-parameter model is cheap to prefill and the run is mostly decode; a bigger model with longer prompts spends more of its time in prefill, which is where the savings land. `tests/test_prefix_cache.py` checks ref counts, LRU eviction, no leaked blocks under preemption, and that cached prefill logits match a from-scratch forward pass.

```bash
python scripts/bench_prefix_cache.py --requests 64 --batch 16
```

## chunked prefill

With prefill-first scheduling, a step that admits a new prompt does no decoding at all, so every request that is mid-stream waits for the whole prompt to run before its next token. With `enable_chunked_prefill=True` each step gets a token budget (`max_num_batched_tokens`): every running decode is scheduled first (one token each), and the leftover budget goes to prefill. A prompt that doesn't fit is split into chunks across several steps, each chunk attending over the K/V earlier chunks already wrote, and the sequence only samples once its final chunk runs. With prefix caching on, a block only becomes shareable once the chunk that fills it is scheduled. Registering every block at allocation (which is fine without chunking) would mean that preempting a half-prefilled sequence leaves never-written blocks findable in the cache. `tests/test_chunked_prefill.py` has a test for exactly that case, and it fails if registration is made eager again.

Same trained GPT, 64 requests arriving at once (19 long 160–200 token prompts with short answers, the rest short prompts with long streamed answers; 4,838 prompt / 3,269 output tokens), batch 16, seed 0, median of 5 runs on a 2-thread cloud CPU:

| policy | decode stalls | engine steps | tokens/sec | ITL p99 | TTFT mean |
|---|---|---|---|---|---|
| prefill-first | 608 | 371 | 2,767 | 11.45 ms | 362 ms |
| **chunked prefill, budget 64** | **0** | **349** | 2,487 | 8.15 ms | 433 ms |
| chunked prefill, budget 128 | 0 | 340 | 1,994 | 14.64 ms | 461 ms |

A *decode stall* is one time a request that was mid-generation got a step with no token for it. **Chunking takes those from 608 to 0, with token-for-token identical outputs.** That column and the step counts are deterministic. The wall-clock columns are not: at 0.8M parameters a 200-token prefill takes 5.8 ms against 4.0 ms for a 16-sequence decode step (median of 30 calls, same CPU), so on a shared 2-core CPU the run-to-run noise is bigger than the effect (in an earlier run the budget-128 config beat prefill-first on throughput). I'm not claiming a latency win from this table. The real payoff comes when prefill is expensive, i.e. a big model with long prompts on a GPU. Tests check that chunked serving matches naive recomputation at budgets that split prompts mid-block, under preemption and together with prefix caching.

```bash
python scripts/bench_chunked_prefill.py --requests 64 --batch 16 --budgets 64 128
```

## speculative decoding

`generate_speculative(target, draft, prompt, n, k)` (`speculative.py`): a cheap draft model guesses the next `k` tokens, then the target checks all of them in **one** forward pass over its paged KV cache (a `prefill` from its frontier through the guesses, with logits after every position). It keeps the longest run of guesses that match its own argmax and adds one token of its own (the correction, or a bonus if every guess was right), so each target pass yields 1 to k+1 tokens and the output is exactly the target's greedy output. Rejected guesses leave stale K/V past each model's frontier; nothing is erased, because the next pass starts at the frontier and `prefill` writes a position before attention reads it. Two drafts: `layer_skip_draft(model, n)`, the target's own first `n` layers sharing its weights (no training), and a separately trained 1-layer GPT (`models/tiny-shakespeare-draft.pt`, 0.05M parameters, val loss 1.889, 3 minutes of `scripts/train_tiny.py --steps 2000 --n-layer 1 --n-head 2 --n-embd 64`).

Target: the 0.8M GPT. 8 requests x 128 tokens, one at a time, greedy, seed 0, median of 5 runs on a 2-thread cloud CPU (Intel Xeon @ 2.60GHz). Every output is checked against plain greedy before the table prints:

| draft | k | acceptance | tokens / target pass | tokens/sec |
|---|---|---|---|---|
| none (plain greedy on the paged cache) | - | - | 1.00 | 777 |
| first 1 of 4 layers | 1 | 17.2% | 1.17 | 573 |
| first 3 of 4 layers | 1 | 46.8% | 1.46 | 499 |
| first 3 of 4 layers | 4 | 22.3% | 1.86 | 353 |
| trained 1-layer GPT | 1 | 44.2% | 1.43 | 728 |
| trained 1-layer GPT | 2 | 32.5% | 1.63 | 562 |
| trained 1-layer GPT | 4 | 20.6% | 1.79 | 383 |

**Identical outputs, up to 1.86x fewer target passes, and slower on this CPU.** That's the honest result. Speculation pays when checking k+1 tokens costs about the same as decoding one and the draft is far cheaper than the target. Neither holds here: on CPU a 5-token verify takes 1.82 ms against 1.32 ms for a 1-token step, and the 1-layer draft still costs 0.38 ms per guess, about 0.29 of a target step, because at 0.8M parameters per-call overhead is a big share of the cost (median of 300 calls each at a 100-token context, same CPU). Char-level greedy text from a much weaker model also agrees with the target less than half the time. Tokens per target pass is the hardware-independent column; it's what a memory-bound GPU decode with a big target would turn into speed, which I haven't measured. `tests/test_speculative.py` checks exact equality with naive greedy for every layer-skip depth and several k, with a perfect draft (exactly k+1 tokens per pass), an unrelated random draft, stop tokens (including one the draft guesses right), a one-token budget, and Qwen2 with grouped-query attention; mutating either frontier update makes them fail.

```bash
python scripts/bench_speculative.py --requests 8 --tokens 128 --drafts 1 3 trained --ks 1 2 4 --repeats 5
```

**Sampled speculation keeps the target's distribution.** With `temperature=` (and optional `top_k=`), both models sample from the same transform of their logits and each guess x is accepted with probability min(1, p(x)/q(x)). At the first rejection the replacement is drawn from max(0, p − q), renormalised; if every guess survives, a bonus token comes from p. That makes every emitted token distributed exactly as plain sampling from the target (Leviathan et al. 2023, Chen et al. 2023). The tests check it by enumeration: on two different tiny GPTs, 3,000 seeded runs of 3 tokens give χ² = 102 against the target's exact distribution over all 125 continuations (124 degrees of freedom; the 0.1% cutoff is 176) and over 500 against the draft's. A unit test checks the first token's distribution against p with a draft that disagrees on purpose. Resampling from p instead of the residual, or accepting every guess, makes them fail. Same setup as above at temperature 0.8 (median of 3; outputs are random, so no token check):

| draft | k | acceptance | tokens / target pass | tokens/sec |
|---|---|---|---|---|
| none (plain sampling) | - | - | 1.00 | 628 |
| first 3 of 4 layers | 2 | 45.3% | 1.88 | 454 |
| trained 1-layer GPT | 1 | 56.6% | 1.55 | 656 |
| trained 1-layer GPT | 4 | 31.0% | 2.18 | 543 |

Acceptance is higher than greedy because a guess can be accepted without being the target's top token. The 1.04x on the k=1 row is inside this CPU's run-to-run noise: the plain baseline measured anywhere from 628 to 812 tokens/sec across today's runs, so it isn't a speedup claim.

**Inside the batched scheduler.** `serve_speculative(target, draft, requests, k)` runs speculation for every request in a continuous batch, on the same scheduler. `num_lookahead_slots=k` makes each decode reserve slots for its guesses (capped where its token budget ends, and preempting when they don't fit), and both models share one BlockManager: a position sits in the same row of the target's KV pool and the draft's, so preemption, prefix caching and chunked prefill need no changes. Each step is one ragged `ModelRunner.extend` that catches every draft cache up and guesses once, batched draft decodes for the other guesses, then one ragged `extend` of the target over each sequence's last token plus its guesses. `tests/test_spec_serving.py` checks greedy output token-for-token against `serve_continuous` with the target alone (layer-skip, perfect and unrelated drafts, preemption, chunked prefill with prefix caching, stop tokens, Qwen2 with GQA), and sampled output against the target's exact distribution: 3,000 copies of one prompt in a single batched run give χ² below the 0.1% cutoff against the target and over 500 against the draft. Skipping the draft's catch-up after an all-accepted step leaves outputs exact but drops the perfect draft below k+1 tokens per step, and the tests catch that too.

Does batching rescue it on CPU? No. 32 requests x 128 tokens, greedy, seed 0, median of 3, 2 threads of an Intel Xeon @ 2.10GHz cloud CPU, with the `index_select` gathers described above; every output is checked against the plain run first:

| max_num_seqs | draft | k | acceptance | tokens / decode step | tokens/sec | vs plain |
|---|---|---|---|---|---|---|
| 1 | none (plain) | - | - | 1.00 | 1,176 | 1.00x |
| 1 | trained 1-layer GPT | 2 | 32.4% | 1.64 | 955 | 0.81x |
| 8 | none (plain) | - | - | 1.00 | 4,208 | 1.00x |
| 8 | trained 1-layer GPT | 1 | 43.2% | 1.43 | 3,414 | 0.81x |
| 32 | none (plain) | - | - | 1.00 | 6,876 | 1.00x |
| 32 | trained 1-layer GPT | 1 | 43.2% | 1.43 | 5,868 | 0.85x |
| 32 | trained 1-layer GPT | 4 | 20.2% | 1.79 | 3,875 | 0.56x |
| 32 | first 3 of 4 layers | 4 | 23.2% | 1.91 | 2,612 | 0.38x |

Batching makes everything faster (plain decoding goes from 1,176 to 6,876 tokens/sec) but speculation stays behind at every batch size: the best row is 0.85x. Batching spreads per-call overhead over more sequences, but it does that for plain decoding too, and each speculative step still adds k draft calls and a (k+1)-token verify per sequence. Acceptance and tokens per step don't move with batch size, as they should not: they depend only on the two models. The full grid (both drafts, k = 1, 2, 4) is printed by:

```bash
python scripts/bench_spec_serving.py --requests 32 --tokens 128 --batch 1 8 32 --drafts trained 3 --ks 1 2 4
```

## int8 KV cache

`serve_continuous(..., kv_dtype="int8")` (also `serve_static`, or `PagedKVCache(model, bm, kv_dtype="int8")`) stores K and V as int8 with one scale per (token, head): the scale is that head vector's absmax / 127, so an outlier in one token or head costs no precision anywhere else, and each element is off by at most half a step. Values are quantized on write and dequantized on gather; attention still runs in the model's dtype. Every path (prefill, decode, ragged `extend`, fixed-shape decode) attends over exactly what the cache stores, even the tokens a prefill just computed, so with int8 on, continuous, static, chunked, preempted, prefix-cached and CUDA-graph-bucketed serving still agree token for token. `tests/test_kv_quant.py` checks that, plus the error bound, zero vectors, per-head isolation, bf16 scales and byte counts.

Memory per cached token, from `PagedKVCache.bytes_per_token`:

| model | full precision | int8 + scales | ratio |
|---|---|---|---|
| this 0.8M GPT (fp32, head_dim 32) | 4,096 B | 1,152 B | 3.56x |
| Qwen2.5-0.5B shape (bf16, 2 K/V heads x 64) | 12,288 B | 6,336 B | 1.94x |

Same trained GPT, the 64 `bench_serving.py` requests (4,219 output tokens), batch 32, seed 0, median of 3 runs on 2 threads of an Intel Xeon @ 2.30GHz cloud CPU:

| | fp32 cache | int8 cache |
|---|---|---|
| held-out loss, nats/char (64 windows x 256 chars, every read through the cache) | 1.53042 | 1.53035 |
| greedy outputs identical to fp32 | - | 40 / 64 (79.6% of tokens before the first difference, on average) |
| **4 MiB KV budget: blocks** | 64 | **227** |
| 4 MiB budget: preemptions / prefill tokens run | 52 / 6,952 | **0 / 3,499** |
| 4 MiB budget: tokens/sec | 4,553 | 4,613 |
| memory to spare (1,024 blocks): tokens/sec | 6,597 | 4,799 |

**Quality is unchanged at this scale** (the loss difference is 0.00007 nats/char, in int8's favour, which is noise). Greedy char-level text diverges somewhere in about a third of the requests: one flipped argmax among near-tied characters changes everything after it, and that's what the table shows, not a loss of quality. **Under a memory budget, int8 holds 3.5x the blocks, so 32 requests run with no preemption and half the prefill recompute.** On this CPU that only breaks even on wall-clock, because quantizing on write and dequantizing on every gather cost about a quarter of throughput when memory isn't the limit (the last row). Wall-clock on this shared 2-core box varies by up to ~30% between runs; preemptions, prefill tokens and the loss are deterministic. On a GPU, where decode is bound by reading the cache, int8 also halves the bytes read per step, but I haven't measured that.

```bash
python scripts/bench_kv_quant.py --requests 64 --batch 32 --budget-kib 4096
```

## online serving: requests that arrive over time

Every table above hands the engine all its requests at t=0. A server doesn't get that: requests arrive while others are mid-stream, and clients disconnect. `LLMEngine` (`engine.py`) is the same scheduler, block manager and runner behind an incremental API, like the `LLMEngine` under vLLM's server: `add_request(prompt, max_new_tokens)` between any two steps, `step()` runs one forward pass and returns the new token for each request that produced one, and `abort(id)` frees a request's batch slot and KV blocks right away, whether it was waiting, halfway through a chunked prefill or decoding. With prefix caching, the blocks an aborted request already prefilled stay findable, as after a normal finish. `tests/test_engine.py` checks that requests added one every few steps (also with chunked prefill, prefix caching and preemption) stream exactly the naive greedy output, that adding everything at once reproduces `serve_continuous` step for step, that an abort in each of the three states leaves every block free and the other requests exact, and that bad requests (empty prompt, zero budget, duplicate id, too big for the cache) are refused.

`scripts/bench_online.py` replays one seeded Poisson arrival trace in real time and measures latency from each request's arrival, so queueing counts. The `bench_serving.py` request mix (64 requests, 4,219 output tokens), trained GPT, greedy, seed 0, median of 3 runs on 2 threads of an Intel Xeon @ 2.10GHz cloud CPU; every run's outputs are checked against `serve_continuous` first:

| arrival rate | policy | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | mean end-to-end | tokens/sec |
|---|---|---|---|---|---|---|---|
| 8 req/s | one at a time | 4.1 ms | 146.7 ms | 0.87 ms | 1.87 ms | 0.079 s | 450 |
| 8 req/s | continuous, batch 16 | 3.4 ms | 5.8 ms | 0.92 ms | 2.61 ms | 0.070 s | 450 |
| 16 req/s | one at a time | 24.9 ms | 167.3 ms | 0.85 ms | 1.20 ms | 0.110 s | 892 |
| 16 req/s | continuous, batch 16 | 2.9 ms | 4.3 ms | 1.03 ms | 2.65 ms | 0.073 s | 888 |
| 32 req/s | one at a time | 801.7 ms | 1,464.2 ms | 0.86 ms | 1.20 ms | 0.807 s | 1,093 |
| 32 req/s | continuous, batch 16 | 2.9 ms | 5.7 ms | 1.28 ms | 4.03 ms | 0.093 s | 1,751 |
| 64 req/s | one at a time | 1,373.3 ms | 2,482.4 ms | 0.85 ms | 1.20 ms | 1.312 s | 1,124 |
| 64 req/s | continuous, batch 16 | 3.1 ms | 6.6 ms | 2.06 ms | 6.60 ms | 0.157 s | 3,222 |

**Below capacity the two policies deliver the same throughput (it's just the arrival rate); the difference is the tail.** One at a time makes a request that lands behind a long one wait for it, so TTFT p99 is already 147 ms at 8 req/s. Past about 17 req/s (one-at-a-time tops out near 1,100 tokens/sec here, at ~66 tokens a request) its queue grows without bound: median TTFT goes to 0.8 s and then 1.4 s. Continuous batching keeps TTFT p99 under 7 ms at every rate because a new request joins the next step. What it pays is inter-token latency: each step carries more sequences, so ITL p99 goes from 1.2 ms to 6.6 ms at 64 req/s. That trade (a slightly slower stream for everyone instead of a long wait for some) is the whole point of continuous batching, and the all-at-t=0 tables can't show it.

```bash
python scripts/bench_online.py --requests 64 --rates 8 16 32 64 --batch 16
```

### an OpenAI-compatible server on top

```bash
pip install -e ".[serve]"
nanoinfer-serve --model models/tiny-shakespeare.pt --port 8000
curl -N localhost:8000/v1/completions -H 'content-type: application/json' \
     -d '{"prompt": "ROMEO:", "max_tokens": 64, "stream": true}'
```

`server.py` puts `/v1/completions` (OpenAI's request and response shape, `stream: true` for server-sent events), `/v1/models` and `/health` on `LLMEngine`. One background task owns the engine: it applies queued adds and aborts between steps and runs each `step()` in a worker thread, so the event loop keeps taking connections during a forward pass, and HTTP handlers never touch the engine mid-step. Every client in flight shares each forward pass. When a streaming client disconnects, its generator is closed, the request is aborted, and the slot and KV blocks go to the next request. Each request can set its own `temperature`, `top_p`, `top_k` and `seed` (below); a field it leaves out takes the server's default, and `n > 1` gets a 400 instead of being silently served as one. `tests/test_server.py` checks completions and streams against naive greedy, 8 concurrent clients decoded together with exact outputs, stop tokens, 400s for bad requests, and an abort on disconnect both through the generator and over a real socket with uvicorn.

**Per-request sampling.** `engine.add_request(prompt, n, sampling=SamplingParams(temperature=0.8, top_p=0.9, top_k=50, seed=1))`, or the same fields in the HTTP request body. Greedy and sampled requests share every forward pass: greedy rows take one batched argmax, and each sampled row applies its own temperature, then top-k, then top-p (the smallest most-likely set with mass >= p, renormalised; the most likely token is always kept) and draws one token. A seeded request owns a `torch.Generator` that only its own tokens consume, so its output depends on the seed and the model, not on what else is in its batches. `tests/test_sampling.py` checks the filters against hand-computed distributions, sampled frequencies against the exact distribution, greedy requests staying exact next to sampled ones, and one seeded request giving the same tokens alone, in a batch of 8, under chunked prefill, with prefix caching, and in a 10-block cache that forces preemption and recompute. Top-p sorts the vocabulary, which is slow on a CPU at Qwen's 151,936 tokens, so it looks at the top 512 tokens first and falls back to the full sort only when they don't reach p (same kept set; tested both ways). `python scripts/bench_sampling.py`, 2-thread Xeon @ 2.30GHz, torch 2.16 CPU, temperature 0.8, top_p 0.9, synthetic N(0,1)·scale logits, median of 5×10 calls:

| logits | batch | full sort | top-512 first |
|---|---:|---:|---:|
| peaked (scale 4) | 1 | 13.35 ms | 4.01 ms |
| peaked (scale 4) | 8 | 103.25 ms | 31.27 ms |
| flat (scale 1, falls back) | 1 | 13.20 ms | 14.01 ms |
| flat (scale 1, falls back) | 8 | 106.41 ms | 112.33 ms |

What HTTP costs, measured: 32 requests (the `bench_serving.py` mix, 2,230 output tokens), all started at once, batch 16, median of 3 on 2 threads of an Intel Xeon @ 2.10GHz cloud CPU. The server runs in its own process with one streaming client per request; outputs are checked to be identical:

| path | tokens/sec | TTFT p50 | TTFT max | engine steps |
|---|---|---|---|---|
| `LLMEngine`, in process | 3,948 | 39.0 ms | 247.5 ms | 223 |
| HTTP + SSE, server in its own process | 1,838 | 149.0 ms | 515.8 ms | 228 |

Less than half the throughput, but most of that isn't the server. A py-spy profile of the server process under the same load (200 Hz, 3 runs) puts 674 samples in `engine.step` and 117 in the event loop's own work (HTTP, JSON, SSE writes), so serving adds about 15% on the server side. The rest is this 2-vCPU box running 32 Python streaming clients next to the server: each engine step took about twice as long as in the direct run because the clients compete for the same two cores. On a real deployment the clients are elsewhere; I haven't measured that.

```bash
python scripts/bench_server.py --requests 32 --batch 16
```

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
- **prefix caching** (in `block_manager.py`): chained block hashes, ref-counted shared blocks, LRU eviction of unreferenced cached blocks; the model runner prefills only the uncached suffix.
- **`scheduler.py`**: prefill-first continuous batching. Finished sequences leave every step. When decode runs out of blocks, the newest sequence gets preempted and requeued for recompute. Optional chunked prefill: decodes first, then prefill chunks under a per-step token budget.
- **`engine.py`**: `LLMEngine`, the online API over the scheduler and runner: `add_request`, `step` (returns streamed tokens), `abort`. `Scheduler.abort` removes a sequence from wherever it is and frees its blocks.
- **`server.py`**: the OpenAI-compatible HTTP server: an asyncio task drives `LLMEngine`, handlers stream tokens as server-sent events, a disconnect aborts the request.
- **`simulate.py`**: a model-free comparison against static batching.
- **`model.py` / `model_runner.py`**: the GPT, and serving it through the paged KV cache (prefill writes K/V for every token, decode gathers K/V through block tables).
- **`paged_attention.py`**: decode attention over the paged cache, two backends behind one call. `torch` gathers each sequence's K/V into a padded tensor and runs SDPA (the runner's default decode does the same with its faster gather); `triton` is a fused kernel that reads K/V block by block straight from the cache with an online softmax, so no gathered copy is built and GQA heads are never expanded. Select it with `serve_continuous(..., attn_backend="triton")`; not yet combined with `cuda_graphs=True`. Tests run the kernel on CPU with `TRITON_INTERPRET=1` (`pip install -e ".[triton]"`).
- **`qwen2.py`**: the Qwen2 / Qwen2.5 architecture (RoPE, grouped-query attention, RMSNorm, SwiGLU) and `load_qwen2(dir, dtype=, device=)` for a local Hugging Face checkpoint (`pip install -e ".[hf]"`). It goes through the same runner and scheduler as the GPT; the cache stores only the K/V heads and expands them to the query heads at attention time. `tests/test_qwen2.py` checks logits and served tokens against Hugging Face's own Qwen2 on small random checkpoints, including under preemption, chunked prefill and prefix caching.
- **`cuda_graph.py`**: decode laid out so a GPU can capture it as a CUDA graph (`serve_continuous(..., cuda_graphs=True)`). A graph replays fixed shapes at fixed addresses, so batches are padded up to vLLM's bucket sizes (1, 2, 4, 8, 16, 24, ...). Padding rows write to a reserved cache slot no sequence owns. Every row gathers a fixed `max_model_len` of K/V, with masking past its length, and inputs are copied into per-bucket static buffers. A batch that doesn't fit a bucket falls back to eager decode. On CPU the same fixed-shape path runs without capture: `tests/test_cuda_graph.py` checks it against eager decode (GPT and Qwen2 with GQA, exact and padded buckets), checks that padding never touches a real sequence's cache rows, and checks that serving through it matches naive recompute under preemption and chunked prefill. The capture/replay test is written but skipped without a GPU.
- **`speculative.py`**: speculative decoding, greedy or sampled: draft guesses, one target pass verifies them, KV frontiers roll back on rejection. `BlockManager.reserve` gives a sequence slots past its real length for the guesses, and `prefill(..., all_logits=True)` returns logits after every position. `serve_speculative` runs it for a whole continuous batch: `Scheduler(num_lookahead_slots=k)` reserves the guess slots, and `ModelRunner.extend` is a ragged batched prefill that verifies every sequence's guesses in one call.
- **stop tokens**: `serve_continuous(..., stop_tokens=load_stop_tokens(dir))` ends a request as soon as it samples one, so its batch slot and KV blocks go to the next request. A request's length is then only an upper limit, and `finish_reasons` says which of the two ended it. The stop token stays in the output, as in Hugging Face `generate`.
- **`tokenizer.py`**: the byte-level BPE tokenizer Qwen2.5 uses, from scratch. `load_tokenizer(dir)` reads a checkpoint's `tokenizer.json`; `encode(text, allow_special=False)` keeps a user who types `<|im_end|>` from ending their own turn; `StreamDecoder` turns tokens into text as they arrive, holding back a character until its last byte is in. `tests/test_tokenizer.py` checks ids and text against Hugging Face's `tokenizers` on a small vocabulary trained in the test, and `scripts/check_qwen_vocab.py` does the same on Qwen's real 151,643-token vocabulary.
- **`chat.py`**: a list of chat messages into prompt tokens, in Qwen2.5's ChatML layout. Control tokens are placed by id and message text is always encoded as text, so a user who types `<|im_end|>` can't end their own turn and open a system one; rendering the template to one string and tokenizing that, the usual way, lets them. `load_chat_format(dir)` takes the default system message from the checkpoint's own Jinja template and refuses a template that lays out a few probe conversations differently. Tool calls aren't supported yet and raise. `tests/test_chat.py` checks ids against Hugging Face's `apply_chat_template` on the template published with Qwen2.5-7B-Instruct.
- **`web/`**: the [live demo](https://suryaj13.github.io/nano-infer/). `web/src/engine/` is a plain-JavaScript port of the block manager, scheduler and model runner; the React app around it has three views: the [race](https://suryaj13.github.io/nano-infer/) (both policies serving the same 32 requests in lockstep on the real model), a [playground](https://suryaj13.github.io/nano-infer/#playground) and the [500-request simulator](https://suryaj13.github.io/nano-infer/#simulator). `tests/test_web_parity.py` checks that the JS scheduler reproduces the Python numbers exactly, that the JS model matches PyTorch's logits and greedy tokens, and that the race's claims hold (same text from both policies, with or without preemption).

## the demo site

```bash
cd web
npm install
npm run dev      # local dev server
npm run build    # writes the static site to ../docs, which GitHub Pages serves
```

The built site in `docs/` is committed, so rebuild before pushing a change to `web/`. UI components are vendored as source under `web/src`: [BoardUI](https://www.boardui.com) (controls and design tokens, MIT), [React Bits](https://reactbits.dev) (split-flap board, status marks, count-up) and [Animate UI](https://animate-ui.com) (sliding number). Their licence files sit next to the code. Type is IBM Plex (OFL).

## roadmap

- [x] paged KV block manager
- [x] continuous batching scheduler with preemption
- [x] static vs continuous simulator
- [x] PyTorch model runner on the paged KV cache, exactness tests vs full recompute
- [x] real tokens/sec: continuous vs static vs one-at-a-time
- [x] in-browser serving of the real model (JS port, logit parity with PyTorch)
- [ ] serve a pretrained model (Qwen2.5-0.5B) on a GPU, tokens/sec vs vLLM
  - done: Qwen2 on the paged KV cache and a safetensors loader, matching Hugging Face on randomly initialised checkpoints (CPU); stop tokens, read from the checkpoint and checked against Hugging Face `generate`
  - done: the tokenizer, with streaming decode, matching Hugging Face `tokenizers`; the chat template (no tool calls), matching `apply_chat_template`
  - done: device placement and dtype. `load_qwen2(dir, dtype="auto", device="cuda")` reads the checkpoint's own dtype (bf16 for Qwen2.5) straight onto the device, and the KV cache, indices and masks follow the model there. Checked on CPU: meta-device tests prove the runner makes nothing off the model's device, and bf16 logits are as close to fp32 as Hugging Face's own bf16. The CUDA test is written but skipped without a GPU. Left: the real weights and the GPU run
- [ ] paged attention kernel (Triton first, then CUDA)
  - done: Triton decode kernel (`paged_attention.py`, PagedAttention-v1 style: one program per sequence × query head, walks the block table, online softmax, grouped-query attention by reading the shared K/V head in place), selectable with `attn_backend="triton"`; checked on CPU under Triton's interpreter against contiguous attention and end to end against naive greedy decoding for the GPT and for Qwen2
  - left: GPU timing vs the PyTorch gather path, the CUDA-graph decode path, then a CUDA version
- [x] prefix caching with ref-counted shared blocks
- [x] chunked prefill to stop long prompts from stalling decode
- [x] int8 KV cache (per-token, per-head scales), exact across every serving path
- [x] online engine: requests added and aborted mid-run (`LLMEngine`), latency under Poisson arrivals
- [x] OpenAI-compatible streaming HTTP server on `LLMEngine` (`/v1/completions`, SSE, abort on disconnect)
- [x] per-request sampling (temperature, top-k, top-p, seed) in one batch, seeded requests independent of their batch
- [ ] speculative decoding
  - done: greedy draft-and-verify for one sequence on the paged KV cache, exact against the target's own greedy output; layer-skip and trained drafts; acceptance, tokens per target pass and CPU tokens/sec measured
  - done: sampled speculation (temperature, top-k) that keeps the target's distribution, checked by exact enumeration
  - done: speculation inside the batched scheduler (`serve_speculative`): lookahead slots in the scheduler, one block table for both models, ragged batched verify; exact against the target served alone under preemption, chunked prefill, prefix caching and stop tokens, and distribution-checked when sampled. Measured on CPU at batch 1, 8 and 32 (slower than plain at every size). Left: a GPU measurement
- [ ] CUDA graphs for decode
  - done: graph-ready decode. Batch-size buckets, a padding slot in the KV cache, a fixed context width, static input buffers, and per-bucket capture/replay on CUDA with eager fallback. On CPU it's checked to match eager decode and naive recompute. Left: running the capture test and timing replay against eager decode on a GPU

Every figure here is regenerated from real simulator runs: `pip install -e ".[viz]" && python scripts/make_figures.py`.

MIT licensed.
