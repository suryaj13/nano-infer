"""Paged-KV serving must produce exactly what naive full recomputation produces."""

import pytest

torch = pytest.importorskip("torch")

from nanoinfer.model import GPT, GPTConfig
from nanoinfer.model_runner import generate_naive, serve_continuous, serve_static


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return GPT(GPTConfig(vocab_size=50, block_size=128, n_layer=2, n_head=2, n_embd=32)).eval()


def _requests(n=10, seed=0):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        plen = int(torch.randint(3, 40, (1,), generator=g))
        out.append((torch.randint(0, 50, (plen,), generator=g).tolist(),
                    int(torch.randint(1, 50, (1,), generator=g))))
    return out


def test_continuous_paged_matches_naive(model):
    reqs = _requests()
    stats = serve_continuous(model, reqs, max_num_seqs=4, num_blocks=64, block_size=8)
    for i, (p, n) in enumerate(reqs):
        assert stats.outputs[i] == generate_naive(model, p, n), i


def test_preemption_recompute_is_exact(model):
    reqs = _requests(12, seed=1)
    need = max(-(-(len(p) + n) // 8) for p, n in reqs)
    stats = serve_continuous(model, reqs, max_num_seqs=8, num_blocks=need + 2, block_size=8)
    assert stats.preemptions > 0
    for i, (p, n) in enumerate(reqs):
        assert stats.outputs[i] == generate_naive(model, p, n), i


def test_static_matches_naive(model):
    reqs = _requests(7, seed=2)
    stats = serve_static(model, reqs, batch_size=3, block_size=8)
    for i, (p, n) in enumerate(reqs):
        assert stats.outputs[i] == generate_naive(model, p, n), i


@pytest.mark.parametrize("budget", [4, 13, 64])
def test_chunked_prefill_matches_naive(model, budget):
    # budgets 4 and 13 split prompts mid-block (block_size 8) and across many steps
    reqs = _requests(10, seed=3)
    stats = serve_continuous(model, reqs, max_num_seqs=4, num_blocks=64, block_size=8,
                             enable_chunked_prefill=True, max_num_batched_tokens=budget)
    for i, (p, n) in enumerate(reqs):
        assert stats.outputs[i] == generate_naive(model, p, n), i
    assert stats.prefill_tokens == sum(len(p) for p, _ in reqs)
    assert len(stats.ttft) == len(reqs) and len(stats.itl) == stats.tokens - len(reqs)


def test_chunked_prefill_with_preemption_and_prefix_cache_is_exact(model):
    g = torch.Generator().manual_seed(4)
    shared = torch.randint(0, 50, (24,), generator=g).tolist()
    reqs = [(shared + torch.randint(0, 50, (5,), generator=g).tolist(), 30) for _ in range(8)]
    need = max(-(-(len(p) + n) // 8) for p, n in reqs)
    stats = serve_continuous(model, reqs, max_num_seqs=6, num_blocks=need + 3, block_size=8,
                             enable_prefix_caching=True, enable_chunked_prefill=True,
                             max_num_batched_tokens=10)
    assert stats.preemptions > 0 and stats.prefix_hit_rate > 0
    for i, (p, n) in enumerate(reqs):
        assert stats.outputs[i] == generate_naive(model, p, n), i


def test_prefill_in_chunks_gives_same_logits_as_one_shot(model):
    from nanoinfer import BlockManager, Sequence
    from nanoinfer.model_runner import ModelRunner, PagedKVCache

    seq = Sequence(list(range(1, 30)), 1)
    bm = BlockManager(8, 8)
    bm.allocate(seq)
    runner = ModelRunner(model, PagedKVCache(model, bm))
    for start, end in [(0, 5), (5, 16), (16, 22)]:
        runner.prefill(seq, start, end)
    chunked = runner.prefill(seq, 22, 29)
    full, _ = model(torch.tensor([seq.tokens]))
    torch.testing.assert_close(chunked, full[0, -1], atol=1e-5, rtol=1e-5)
    with pytest.raises(ValueError):
        runner.prefill(seq, 10, 10)
    with pytest.raises(ValueError):
        runner.prefill(seq, 0, 30)


def test_chunked_prefill_removes_decode_stalls(model):
    # r0 streams 40 tokens; r1 finishes fast, freeing a slot for r2's long prompt mid-stream
    reqs = [([1, 2, 3], 40), ([4, 5, 6], 2), (list(range(50)) * 2, 3)]
    first = serve_continuous(model, reqs, max_num_seqs=2, num_blocks=64, block_size=8)
    chunk = serve_continuous(model, reqs, max_num_seqs=2, num_blocks=64, block_size=8,
                             enable_chunked_prefill=True, max_num_batched_tokens=16)
    assert first.decode_stalls == 1  # r0 gets no token in the step that prefills r2
    assert chunk.decode_stalls == 0  # r2 is prefilled in chunks alongside r0's decodes
    assert chunk.outputs == first.outputs
