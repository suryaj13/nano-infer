"""Fixed-shape decode (the CUDA-graph path) must give what eager decode gives.

CI has no GPU, so the static path runs eagerly here: same buffers, same padding, same masks, just
not captured. The capture test at the bottom runs only where CUDA exists.
"""

import pytest

torch = pytest.importorskip("torch")

from nanoinfer import BlockManager
from nanoinfer.cuda_graph import DecodeGraphs, default_batch_sizes
from nanoinfer.model import GPT, GPTConfig
from nanoinfer.model_runner import ModelRunner, PagedKVCache, generate_naive, serve_continuous
from nanoinfer.qwen2 import Qwen2, Qwen2Config
from nanoinfer.sequence import Sequence

VOCAB = 50


def make(kind: str, device: str = "cpu"):
    torch.manual_seed(0)
    with torch.device(device):
        if kind == "qwen2":  # GQA: 4 query heads over 2 K/V heads
            return Qwen2(Qwen2Config(vocab_size=VOCAB, n_layer=2, n_head=4, n_kv_head=2,
                                     n_embd=32, n_inner=80)).eval()
        return GPT(GPTConfig(vocab_size=VOCAB, block_size=64, n_layer=2, n_head=2,
                             n_embd=32)).eval()


def setup(kind, n_seqs, block_size=4, max_model_len=40, sizes=(1, 2, 4, 8), device="cpu"):
    """A runner whose sequences have ragged lengths and are all ready to decode."""
    model = make(kind, device)
    bm = BlockManager(64, block_size)
    cache = PagedKVCache(model, bm, pad_slot=True)
    graphs = DecodeGraphs(model, cache, max_model_len, sizes)
    runner = ModelRunner(model, cache, decode_graphs=graphs)
    g = torch.Generator().manual_seed(n_seqs)
    seqs = []
    for i in range(n_seqs):
        plen = 1 + (7 * i + 3) % 29  # 3, 10, 17, ...: crosses block boundaries
        s = Sequence(prompt=torch.randint(0, VOCAB, (plen,), generator=g).tolist(),
                     max_new_tokens=8)
        bm.allocate(s)
        runner.prefill(s)
        s.append(int(torch.randint(0, VOCAB, (1,), generator=g)))
        bm.append_slot(s)
        seqs.append(s)
    return model, bm, cache, graphs, runner, seqs


def test_default_batch_sizes():
    assert default_batch_sizes(1) == [1]
    assert default_batch_sizes(4) == [1, 2, 4]
    assert default_batch_sizes(10) == [1, 2, 4, 8, 10]
    assert default_batch_sizes(32) == [1, 2, 4, 8, 16, 24, 32]
    with pytest.raises(ValueError):
        default_batch_sizes(0)


def test_bucket_is_smallest_that_fits():
    *_, graphs, _, _ = setup("gpt", 0)
    assert [graphs.bucket(b) for b in (1, 2, 3, 4, 5, 8, 9)] == [1, 2, 4, 4, 8, 8, None]


@pytest.mark.parametrize("kind", ["gpt", "qwen2"])
@pytest.mark.parametrize("n", [1, 2, 3, 5, 8])  # exact buckets and padded ones
def test_static_decode_matches_eager(kind, n):
    _, _, _, graphs, runner, seqs = setup(kind, n)
    eager = runner.decode(seqs)
    static = graphs.run(seqs)  # rewrites the same slots with the same K/V
    assert static.shape == eager.shape == (n, VOCAB)
    torch.testing.assert_close(static, eager, atol=1e-5, rtol=1e-5)
    assert graphs.num_steps == 1


def test_padding_rows_only_touch_the_pad_slot():
    _, _, cache, graphs, _, seqs = setup("qwen2", 3)  # 3 rows in the size-4 bucket
    before_k = [k.clone() for k in cache.k]
    graphs.run(seqs)
    new = {cache.slot_list(s, s.num_tokens - 1, s.num_tokens)[0] for s in seqs}
    for li, k in enumerate(cache.k):
        changed = set((k != before_k[li]).any(-1).any(-1).nonzero().flatten().tolist())
        assert changed <= new | {cache.pad_slot}, li
        assert cache.pad_slot in changed  # the padding row really did write somewhere


def test_buffers_are_reused_across_steps():
    _, bm, _, graphs, runner, seqs = setup("gpt", 3)
    graphs.run(seqs)
    buf = graphs.bufs[4]
    ptrs = {name: t.data_ptr() for name, t in buf.items() if name != "logits"}
    for s in seqs:  # a second step, one token longer: same buffers, new contents
        s.append(1)
        bm.append_slot(s)
    torch.testing.assert_close(graphs.run(seqs), runner.decode(seqs), atol=1e-5, rtol=1e-5)
    assert {name: t.data_ptr() for name, t in buf.items() if name != "logits"} == ptrs
    assert list(graphs.bufs) == [4]


def test_runner_falls_back_to_eager_when_a_batch_does_not_fit():
    _, bm, _, graphs, runner, seqs = setup("gpt", 3, sizes=(1, 2))
    torch.testing.assert_close(runner.decode_step(seqs), runner.decode(seqs))  # 3 > 2 rows
    assert (graphs.num_steps, runner.num_eager_decodes) == (0, 1)
    runner.decode_step(seqs[:2])
    assert (graphs.num_steps, runner.num_eager_decodes) == (1, 1)
    long = seqs[1]
    while long.num_tokens <= graphs.max_model_len:  # past the fixed context width
        long.append(1)
        bm.append_slot(long)
    assert not graphs.can_run([long])
    runner.decode_step([long])
    assert (graphs.num_steps, runner.num_eager_decodes) == (1, 2)
    with pytest.raises(ValueError, match="doesn't fit"):
        graphs.run([long])
    with pytest.raises(ValueError, match="empty"):
        graphs.run([])


def test_bad_configurations_are_refused():
    model = make("gpt")
    bm = BlockManager(8, 4)
    with pytest.raises(ValueError, match="pad_slot"):
        DecodeGraphs(model, PagedKVCache(model, bm), 16)
    cache = PagedKVCache(model, bm, pad_slot=True)
    assert cache.pad_slot == 32 and cache.k[0].shape[0] == 33
    with pytest.raises(ValueError, match="positions"):
        DecodeGraphs(model, cache, 65)  # GPT here has 64 learned positions
    with pytest.raises(ValueError, match="max_model_len"):
        DecodeGraphs(model, cache, 0)
    for sizes in ((), (0, 2)):
        with pytest.raises(ValueError, match="batch sizes"):
            DecodeGraphs(model, cache, 16, sizes)
    other = DecodeGraphs(model, PagedKVCache(model, bm, pad_slot=True), 16)
    with pytest.raises(ValueError, match="this runner"):
        ModelRunner(model, cache, decode_graphs=other)


def _requests(n, seed):
    g = torch.Generator().manual_seed(seed)
    return [(torch.randint(0, VOCAB, (int(torch.randint(3, 25, (1,), generator=g)),),
                           generator=g).tolist(), int(torch.randint(1, 30, (1,), generator=g)))
            for _ in range(n)]


@pytest.mark.parametrize("kind", ["gpt", "qwen2"])
@pytest.mark.parametrize("opts", [
    {"num_blocks": 64},
    {"num_blocks": 10, "max_num_seqs": 6},  # tight: forces preemption + recompute
    {"num_blocks": 64, "enable_chunked_prefill": True, "max_num_batched_tokens": 7},
])
def test_serving_with_graph_decode_matches_naive(kind, opts):
    model = make(kind)
    reqs = _requests(10, seed=4)
    kw = {"max_num_seqs": 5, "block_size": 8, **opts}
    stats = serve_continuous(model, reqs, cuda_graphs=True, **kw)
    for i, (p, n) in enumerate(reqs):
        assert stats.outputs[i] == generate_naive(model, p, n), i
    assert stats.graph_decode_steps > 0 and stats.eager_decode_steps == 0
    if opts["num_blocks"] == 10:
        assert stats.preemptions > 0


def test_short_max_model_len_mixes_graph_and_eager_steps():
    model = make("gpt")
    reqs = _requests(6, seed=5)
    stats = serve_continuous(model, reqs, max_num_seqs=4, block_size=8, cuda_graphs=True,
                             max_model_len=24)
    for i, (p, n) in enumerate(reqs):
        assert stats.outputs[i] == generate_naive(model, p, n), i
    assert stats.graph_decode_steps > 0 and stats.eager_decode_steps > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need a GPU")
def test_cuda_graph_capture_and_replay_match_eager():
    _, bm, _, graphs, runner, seqs = setup("qwen2", 3, device="cuda")
    graphs.capture_all()
    assert set(graphs.graphs) == {1, 2, 4, 8}
    for _ in range(3):  # replays see new inputs through the same buffers
        torch.testing.assert_close(graphs.run(seqs), runner.decode(seqs), atol=1e-4, rtol=1e-4)
        for s in seqs:
            s.append(1)
            bm.append_slot(s)
