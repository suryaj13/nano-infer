"""Prefix caching: ref-counted shared blocks, LRU eviction, and exact outputs with a real model."""

import pytest

from nanoinfer import BlockManager, OutOfBlocks, Scheduler, Sequence

BS = 4


def bm(num_blocks=16):
    return BlockManager(num_blocks, BS, enable_prefix_caching=True)


def seq(tokens, max_new=4):
    return Sequence(prompt=list(tokens), max_new_tokens=max_new)


SYSTEM = list(range(100, 108))  # two full blocks of shared "system prompt"


def test_shared_prefix_reuses_physical_blocks_with_refcounts():
    m = bm()
    a, b = seq(SYSTEM + [1, 2, 3]), seq(SYSTEM + [7, 8])
    m.allocate(a)
    m.allocate(b)
    ta, tb = m.tables[a.id], m.tables[b.id]
    assert ta[:2] == tb[:2] and ta[2] != tb[2]  # prefix shared, private tails
    assert [m.ref_count(x) for x in ta[:2]] == [2, 2]
    assert m.num_cached_tokens(a) == 0 and m.num_cached_tokens(b) == 8
    assert m.num_free == 16 - 4  # 2 shared + 1 tail each
    assert m.prefix_hit_tokens == 8 and m.prefix_query_tokens == 21


def test_chained_hash_does_not_match_same_block_after_different_prefix():
    m = bm()
    m.allocate(seq([1, 2, 3, 4, 5, 6, 7, 8, 0]))
    other = seq([9, 9, 9, 9, 5, 6, 7, 8, 0])  # block 2 tokens match, prefix doesn't
    m.allocate(other)
    assert m.num_cached_tokens(other) == 0


def test_fully_cached_prompt_still_recomputes_last_block():
    m = bm()
    m.allocate(seq(SYSTEM))
    again = seq(SYSTEM)
    assert m.uncached_tokens(again) == BS  # prefill must run >= 1 token to get logits
    m.allocate(again)
    assert m.num_cached_tokens(again) == 4


def test_freed_blocks_stay_cached_until_evicted():
    m = bm(num_blocks=4)
    a = seq(SYSTEM + [1])
    m.allocate(a)
    m.free(a)
    assert m.num_free == 4  # evictable blocks still count as free
    b = seq(SYSTEM + [2])
    m.allocate(b)
    assert m.num_cached_tokens(b) == 8  # revived from the evictable pool
    m.free(b)
    # an unrelated 4-block prompt needs all memory: cached blocks get evicted
    big = seq(range(200, 216))
    m.allocate(big)
    m.free(big)
    assert m.uncached_tokens(seq(SYSTEM + [3])) == 9


def test_lru_evicts_least_recently_freed_and_tail_first():
    m = bm(num_blocks=3)
    a = seq(SYSTEM + [1])  # all 3 blocks: 2 hashed + 1 private partial
    m.allocate(a)
    m.free(a)  # private partial -> plain free list, hashed blocks -> evictable
    m.allocate(seq(range(300, 308)))  # 2 blocks: the plain free one, then must evict 1
    # the tail of the prefix (block 2) went first, so block 1 of SYSTEM is still a hit
    assert m.uncached_tokens(seq(SYSTEM + [5])) == 9 - BS


def test_can_allocate_counts_revived_blocks_and_oom_leaves_state_intact():
    m = bm(num_blocks=3)
    a = seq(SYSTEM + [1])
    m.allocate(a)
    m.free(a)
    # 3 blocks needed; the 2 cached ones are revived out of the free pool, 1 fresh block
    b = seq(SYSTEM + [1, 2, 3, 4, 5])  # 13 tokens -> 4 blocks
    assert not m.can_allocate(b)
    before = (m.num_free, dict(m._hash_to_block))
    with pytest.raises(OutOfBlocks):
        m.allocate(b)
    assert (m.num_free, m._hash_to_block) == before
    assert b.id not in m.tables


def test_caching_off_never_shares():
    m = BlockManager(16, BS)
    a, b = seq(SYSTEM + [1]), seq(SYSTEM + [2])
    m.allocate(a)
    m.allocate(b)
    assert set(m.tables[a.id]).isdisjoint(m.tables[b.id])
    assert m.num_cached_tokens(b) == 0 and m.prefix_hit_rate == 0.0


def test_scheduler_with_prefix_cache_drains_without_leaks_under_pressure():
    m = bm(num_blocks=10)
    sched = Scheduler(m, max_num_seqs=4)
    seqs = [seq(SYSTEM + [i, i + 1], max_new=10) for i in range(6)]
    for s in seqs:
        sched.add(s)
    steps = 0
    while sched.has_work:
        batch = sched.schedule()
        assert batch.seqs
        sched.update(batch, [1] * len(batch.seqs))
        steps += 1
        assert steps < 5000
    assert all(s.done and len(s.output) == 10 for s in seqs)
    assert sched.num_preemptions > 0
    assert m.num_free == 10 and all(m.ref_count(b) == 0 for b in range(10))
    assert sched.num_prefill_tokens < sum(s.num_tokens for s in seqs)


# -- real model: cached prefill must be token-for-token identical -------------------------

torch = pytest.importorskip("torch")

from nanoinfer.model import GPT, GPTConfig
from nanoinfer.model_runner import generate_naive, serve_continuous


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return GPT(GPTConfig(vocab_size=50, block_size=128, n_layer=2, n_head=2, n_embd=32)).eval()


def _shared_prefix_requests(n, seed):
    g = torch.Generator().manual_seed(seed)
    system = torch.randint(0, 50, (21,), generator=g).tolist()  # not block-aligned on purpose
    reqs = []
    for _ in range(n):
        tail = torch.randint(0, 50, (int(torch.randint(1, 15, (1,), generator=g)),),
                             generator=g).tolist()
        reqs.append((system + tail, int(torch.randint(1, 30, (1,), generator=g))))
    reqs.append((system[:16], 5))  # prompt fully covered by cached blocks
    return reqs


def test_prefix_cached_serving_matches_naive(model):
    reqs = _shared_prefix_requests(10, seed=3)
    stats = serve_continuous(model, reqs, max_num_seqs=3, num_blocks=64, block_size=8,
                             enable_prefix_caching=True)
    assert stats.prefix_hit_rate > 0
    assert stats.prefill_tokens < sum(len(p) for p, _ in reqs)
    for i, (p, n) in enumerate(reqs):
        assert stats.outputs[i] == generate_naive(model, p, n), i


def test_prefix_cache_with_preemption_is_exact(model):
    reqs = _shared_prefix_requests(12, seed=4)
    need = max(-(-(len(p) + n) // 8) for p, n in reqs)
    stats = serve_continuous(model, reqs, max_num_seqs=8, num_blocks=need + 3, block_size=8,
                             enable_prefix_caching=True)
    assert stats.preemptions > 0
    for i, (p, n) in enumerate(reqs):
        assert stats.outputs[i] == generate_naive(model, p, n), i


def test_cached_prefill_logits_match_full_prefill(model):
    """Greedy tokens from a random tiny model barely depend on context, so also compare
    logits: prefill over a cached prefix must equal a from-scratch prefill."""
    from nanoinfer.model_runner import ModelRunner, PagedKVCache

    g = torch.Generator().manual_seed(5)
    system = torch.randint(0, 50, (24,), generator=g).tolist()
    m = BlockManager(16, 8, enable_prefix_caching=True)
    runner = ModelRunner(model, PagedKVCache(model, m))
    first = seq(system + [1, 2])
    m.allocate(first)
    runner.prefill(first)
    for tail in ([3], [4, 5, 6, 7, 8, 9]):
        s = seq(system + tail)
        m.allocate(s)
        assert m.num_cached_tokens(s) == 24
        cached = runner.prefill(s)
        ref, _ = model(torch.tensor([s.tokens]))
        torch.testing.assert_close(cached, ref[0, -1], atol=1e-5, rtol=1e-5)
