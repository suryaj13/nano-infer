"""int8 KV cache: the quantizer's error bound, the memory it saves, and serving on top of it.

Two different claims are checked:
- consistency (exact): every serving path attends over exactly what the cache stores, so with
  int8 on, continuous, static, chunked, preempted and prefix-cached serving all agree token for
  token, and fixed-shape decode matches eager decode, just as they do in full precision
- closeness (a tolerance): int8 logits stay near full-precision logits. They are not equal;
  scripts/bench_kv_quant.py measures how near on the trained model
"""

import pytest

torch = pytest.importorskip("torch")

from nanoinfer import BlockManager
from nanoinfer.cuda_graph import DecodeGraphs
from nanoinfer.model import GPT, GPTConfig
from nanoinfer.model_runner import (
    ModelRunner,
    PagedKVCache,
    dequantize_int8,
    quantize_int8,
    serve_continuous,
    serve_static,
)
from nanoinfer.qwen2 import Qwen2, Qwen2Config
from nanoinfer.sequence import Sequence

VOCAB = 50


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return GPT(GPTConfig(vocab_size=VOCAB, block_size=128, n_layer=2, n_head=2,
                         n_embd=32)).eval()


def _requests(n=10, seed=0):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        plen = int(torch.randint(3, 40, (1,), generator=g))
        out.append((torch.randint(0, VOCAB, (plen,), generator=g).tolist(),
                    int(torch.randint(1, 40, (1,), generator=g))))
    return out


# --- the quantizer -------------------------------------------------------------------------

def test_roundtrip_error_is_at_most_half_a_step():
    x = torch.randn(64, 4, 16, generator=torch.Generator().manual_seed(0)) * 3
    q, scale = quantize_int8(x)
    assert q.dtype == torch.int8 and scale.shape == (64, 4, 1) and scale.dtype == x.dtype
    err = (dequantize_int8(q, scale) - x).abs()
    assert bool((err <= scale / 2 + 1e-6).all())
    # the largest element of every vector is hit exactly (it maps to +-127)
    assert int(q.abs().amax(-1).min()) == 127


def test_zero_vector_roundtrips_exactly():
    x = torch.zeros(3, 2, 8)
    x[1, 0] = torch.linspace(-1, 1, 8)
    q, scale = quantize_int8(x)
    y = dequantize_int8(q, scale)
    assert torch.equal(y[0], x[0]) and torch.equal(y[2], x[2])
    assert not torch.isnan(y).any()


def test_outlier_in_one_head_leaves_the_other_alone():
    x = torch.randn(1, 2, 16, generator=torch.Generator().manual_seed(1))
    base = dequantize_int8(*quantize_int8(x))[0, 1]
    x[0, 0, 3] = 1000.0
    assert torch.equal(dequantize_int8(*quantize_int8(x))[0, 1], base)


def test_bf16_scales_stay_bf16():
    x = torch.randn(5, 2, 8).to(torch.bfloat16)
    q, scale = quantize_int8(x)
    assert scale.dtype == torch.bfloat16
    assert (dequantize_int8(q, scale).float() - x.float()).abs().max() < 0.05


# --- the cache -----------------------------------------------------------------------------

def test_storage_and_bytes_per_token(model):
    bm = BlockManager(4, 8)
    full, q8 = PagedKVCache(model, bm), PagedKVCache(model, bm, kv_dtype="int8")
    assert q8.k[0].dtype == q8.v[0].dtype == torch.int8 and q8.k_scale[0].shape == (32, 2, 1)
    # 2 layers x (K, V) x 2 heads x 16 dims
    assert full.bytes_per_token == 2 * 2 * 2 * 16 * 4
    assert q8.bytes_per_token == 2 * 2 * 2 * (16 + 4)  # int8 values plus an fp32 scale


def test_qwen2_bf16_gqa_cache_on_meta():
    with torch.device("meta"):
        m = Qwen2(Qwen2Config(vocab_size=VOCAB, n_layer=2, n_head=4, n_kv_head=2, n_embd=64,
                              n_inner=80)).to(torch.bfloat16)
    full = PagedKVCache(m, BlockManager(4, 8))
    q8 = PagedKVCache(m, BlockManager(4, 8), kv_dtype="int8")
    assert q8.k[0].shape == (32, 2, 16) and q8.k_scale[0].dtype == torch.bfloat16
    assert full.bytes_per_token == 2 * 2 * 2 * 16 * 2
    assert q8.bytes_per_token == 2 * 2 * 2 * (16 + 2)


def test_unknown_kv_dtype_is_refused(model):
    with pytest.raises(ValueError, match="kv_dtype"):
        PagedKVCache(model, BlockManager(4, 8), kv_dtype="fp8")
    with pytest.raises(ValueError, match="kv_dtype"):
        serve_continuous(model, _requests(1), kv_dtype="int4")


def test_write_returns_what_gather_reads(model):
    cache = PagedKVCache(model, BlockManager(4, 8), kv_dtype="int8")
    k, v = torch.randn(2, 5, 2, 16).unbind(0)
    slots = torch.tensor([3, 9, 10, 17, 30])
    sk, sv = cache.write(1, slots, k, v)
    gk, gv = cache.gather(1, slots.view(1, 5))
    assert torch.equal(gk[0], sk) and torch.equal(gv[0], sv)
    assert not torch.equal(sk, k)  # it really is quantized


# --- serving: consistency between paths (exact) --------------------------------------------

def test_int8_paths_agree_exactly(model):
    reqs = _requests(10, seed=4)
    kw = {"kv_dtype": "int8", "block_size": 8}
    base = serve_continuous(model, reqs, max_num_seqs=4, num_blocks=64, **kw).outputs
    assert serve_static(model, reqs, batch_size=3, **kw).outputs == base
    for budget in (4, 13):
        chunked = serve_continuous(model, reqs, max_num_seqs=4, num_blocks=64,
                                   enable_chunked_prefill=True, max_num_batched_tokens=budget,
                                   **kw)
        assert chunked.outputs == base, budget
    need = max(-(-(len(p) + n) // 8) for p, n in reqs)
    tight = serve_continuous(model, reqs, max_num_seqs=8, num_blocks=need + 2, **kw)
    assert tight.preemptions > 0 and tight.outputs == base


def test_int8_prefix_caching_agrees(model):
    g = torch.Generator().manual_seed(5)
    shared = torch.randint(0, VOCAB, (20,), generator=g).tolist()
    reqs = [(shared + torch.randint(0, VOCAB, (k,), generator=g).tolist(), 12)
            for k in (1, 4, 9, 2)]
    kw = {"kv_dtype": "int8", "block_size": 8, "max_num_seqs": 1, "num_blocks": 64}
    plain = serve_continuous(model, reqs, **kw)
    cached = serve_continuous(model, reqs, enable_prefix_caching=True, **kw)
    assert cached.prefix_hit_rate > 0 and cached.outputs == plain.outputs


def test_int8_fixed_shape_decode_matches_eager(model):
    bm = BlockManager(64, 4)
    cache = PagedKVCache(model, bm, pad_slot=True, kv_dtype="int8")
    graphs = DecodeGraphs(model, cache, 48, (1, 2, 4, 8))
    runner = ModelRunner(model, cache)
    g = torch.Generator().manual_seed(6)
    seqs = []
    for i in range(5):
        s = Sequence(prompt=torch.randint(0, VOCAB, (3 + 7 * i,), generator=g).tolist(),
                     max_new_tokens=4)
        bm.allocate(s)
        runner.prefill(s)
        s.append(int(torch.randint(0, VOCAB, (1,), generator=g)))
        bm.append_slot(s)
        seqs.append(s)
    eager = runner.decode(seqs)
    assert torch.allclose(graphs.run(seqs), eager, atol=1e-5)


def test_int8_serving_with_cuda_graph_buckets(model):
    reqs = _requests(8, seed=7)
    kw = {"kv_dtype": "int8", "block_size": 8, "max_num_seqs": 4, "num_blocks": 64}
    assert (serve_continuous(model, reqs, cuda_graphs=True, **kw).outputs
            == serve_continuous(model, reqs, **kw).outputs)


# --- closeness to full precision (a tolerance) ---------------------------------------------

def test_int8_logits_close_to_full_precision(model):
    g = torch.Generator().manual_seed(8)
    tokens = torch.randint(0, VOCAB, (60,), generator=g).tolist()
    out = {}
    for kv in (None, "int8"):
        bm = BlockManager(16, 8)
        runner = ModelRunner(model, PagedKVCache(model, bm, kv_dtype=kv))
        s = Sequence(prompt=tokens, max_new_tokens=1)
        bm.allocate(s)
        runner.prefill(s, 0, 30)  # the second half attends over cached (quantized) K/V
        out[kv] = runner.prefill(s, 30, 60, all_logits=True)
    diff = (out["int8"] - out[None]).abs().max()
    spread = out[None].std()
    assert 0 < diff < 0.05 * spread
