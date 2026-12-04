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
