"""Paged decode attention: both backends vs. plain attention over contiguous K/V.

The Triton kernel runs under Triton's interpreter here (CPU), so these check the kernel's
indexing and online softmax, not its speed.
"""

import os

import pytest

torch = pytest.importorskip("torch")
os.environ.setdefault("TRITON_INTERPRET", "1")  # must be set before the kernel is imported

from nanoinfer.model import GPT, GPTConfig
from nanoinfer.model_runner import generate_naive, serve_continuous
from nanoinfer.paged_attention import paged_attention
from nanoinfer.qwen2 import Qwen2, Qwen2Config

try:
    import triton  # noqa: F401
    HAVE_TRITON = True
except ImportError:
    HAVE_TRITON = False
needs_triton = pytest.mark.skipif(not HAVE_TRITON, reason="triton not installed")
BACKENDS = ["torch", pytest.param("triton", marks=needs_triton)]


def _scatter(lens, block_size, num_blocks, h, d, seed=0):
    """Random contexts placed in shuffled physical blocks. Returns cache, tables and the
    contiguous K/V of each sequence, for computing the expected answer."""
    g = torch.Generator().manual_seed(seed)
    k_cache = torch.randn(num_blocks * block_size, h, d, generator=g)
    v_cache = torch.randn(num_blocks * block_size, h, d, generator=g)
    free = torch.randperm(num_blocks, generator=g).tolist()
    width = max(-(-n // block_size) for n in lens)
    tables = torch.full((len(lens), width), 10_000, dtype=torch.long)  # padding never read
    contig = []
    for i, n in enumerate(lens):
        blocks = [free.pop() for _ in range(-(-n // block_size))]
        tables[i, : len(blocks)] = torch.tensor(blocks)
        slots = torch.tensor([blocks[p // block_size] * block_size + p % block_size
                              for p in range(n)])
        contig.append((k_cache[slots], v_cache[slots]))
    return k_cache, v_cache, tables, contig


def _expected(q, contig):
    """Plain softmax attention per sequence; K/V heads repeated for grouped-query attention."""
    out = []
    for i, (k, v) in enumerate(contig):
        groups = q.shape[1] // k.shape[1]
        k, v = k.repeat_interleave(groups, dim=1), v.repeat_interleave(groups, dim=1)
        att = torch.softmax(torch.einsum("hd,thd->ht", q[i], k) / q.shape[-1] ** 0.5, -1)
        out.append(torch.einsum("ht,thd->hd", att, v))
    return torch.stack(out)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("block_size,head_dim", [(8, 16), (16, 32), (5, 12)])
def test_matches_contiguous_attention(backend, block_size, head_dim):
    # lengths cover: 1 token, exactly one block, one past a boundary, many blocks
    lens = [1, block_size, block_size + 1, 7 * block_size - 3]
    k_cache, v_cache, tables, contig = _scatter(lens, block_size, 40, 3, head_dim)
    q = torch.randn(len(lens), 3, head_dim, generator=torch.Generator().manual_seed(1))
    got = paged_attention(q, k_cache, v_cache, tables, torch.tensor(lens), block_size,
                          backend=backend)
    torch.testing.assert_close(got, _expected(q, contig), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("n_head,n_kv_head", [(4, 2), (6, 1), (4, 4)])
def test_grouped_query_attention(backend, n_head, n_kv_head):
    lens = [2, 9, 30]
    k_cache, v_cache, tables, contig = _scatter(lens, 8, 16, n_kv_head, 16, seed=7)
    q = torch.randn(len(lens), n_head, 16, generator=torch.Generator().manual_seed(8))
    got = paged_attention(q, k_cache, v_cache, tables, torch.tensor(lens), 8, backend=backend)
    torch.testing.assert_close(got, _expected(q, contig), atol=1e-5, rtol=1e-5)


@needs_triton
def test_triton_matches_torch_large_scores():
    # big logits stress the online softmax rescaling (a naive exp would overflow)
    lens = [3, 40, 129]
    k_cache, v_cache, tables, _ = _scatter(lens, 16, 20, 2, 32, seed=3)
    q = 50 * torch.randn(3, 2, 32, generator=torch.Generator().manual_seed(4))
    args = (q, k_cache, v_cache, tables, torch.tensor(lens), 16)
    want = paged_attention(*args, backend="torch")
    got = paged_attention(*args, backend="triton")
    assert torch.isfinite(got).all()
    torch.testing.assert_close(got, want, atol=1e-4, rtol=1e-4)


@needs_triton
def test_serving_with_triton_backend_matches_naive():
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=50, block_size=128, n_layer=2, n_head=2, n_embd=32)).eval()
    g = torch.Generator().manual_seed(5)
    reqs = [(torch.randint(0, 50, (int(torch.randint(3, 30, (1,), generator=g)),),
                           generator=g).tolist(), 12) for _ in range(5)]
    stats = serve_continuous(model, reqs, max_num_seqs=3, num_blocks=32, block_size=8,
                             attn_backend="triton")
    for i, (p, n) in enumerate(reqs):
        assert stats.outputs[i] == generate_naive(model, p, n), i


@needs_triton
def test_qwen2_gqa_serving_with_triton_backend_matches_naive():
    # 4 query heads share 2 K/V heads: the kernel reads the shared head in place, no expansion
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=64, n_layer=2, n_head=4, n_kv_head=2, n_embd=32, n_inner=64)
    model = Qwen2(cfg).eval()
    g = torch.Generator().manual_seed(6)
    reqs = [(torch.randint(0, 64, (int(torch.randint(3, 25, (1,), generator=g)),),
                           generator=g).tolist(), 10) for _ in range(4)]
    stats = serve_continuous(model, reqs, max_num_seqs=3, num_blocks=32, block_size=8,
                             attn_backend="triton")
    for i, (p, n) in enumerate(reqs):
        assert stats.outputs[i] == generate_naive(model, p, n), i


def test_empty_batch():
    k = torch.zeros(16, 2, 4)
    out = paged_attention(torch.zeros(0, 2, 4), k, k, torch.zeros(0, 1, dtype=torch.long),
                          torch.zeros(0, dtype=torch.long), 8)
    assert out.shape == (0, 2, 4)


@pytest.mark.parametrize("case,match", [
    ("zero_len", "at least one token"),
    ("past_table", "past the end"),
    ("bad_block_size", "block_size must be positive"),
    ("head_mismatch", "don't match"),
    ("kv_mismatch", "!="),
    ("backend", "unknown backend"),
])
def test_rejects_bad_inputs(case, match):
    q, k, v = torch.zeros(2, 2, 4), torch.zeros(32, 2, 4), torch.zeros(32, 2, 4)
    tables, lens, bs, backend = torch.zeros(2, 2, dtype=torch.long), torch.tensor([3, 9]), 8, "torch"
    if case == "zero_len":
        lens = torch.tensor([0, 3])
    elif case == "past_table":
        lens = torch.tensor([3, 17])  # 2 blocks of 8 hold at most 16 tokens
    elif case == "bad_block_size":
        bs = 0
    elif case == "head_mismatch":
        q = torch.zeros(2, 3, 4)
    elif case == "kv_mismatch":
        v = torch.zeros(16, 2, 4)
    elif case == "backend":
        backend = "cuda"
    with pytest.raises(ValueError, match=match):
        paged_attention(q, k, v, tables, lens, bs, backend=backend)


def test_runner_rejects_unknown_backend():
    model = GPT(GPTConfig(vocab_size=10, block_size=16, n_layer=1, n_head=1, n_embd=8))
    with pytest.raises(ValueError, match="attn_backend"):
        serve_continuous(model, [([1, 2], 1)], num_blocks=4, block_size=4, attn_backend="flash")


def test_runner_rejects_triton_with_cuda_graphs():
    model = GPT(GPTConfig(vocab_size=10, block_size=16, n_layer=1, n_head=1, n_embd=8))
    with pytest.raises(ValueError, match="decode_graphs"):
        serve_continuous(model, [([1, 2], 1)], num_blocks=4, block_size=4, cuda_graphs=True,
                         attn_backend="triton")
