"""Chunked prefill: token budget per step, decodes never stall, outputs unchanged."""

import pytest

from nanoinfer import BlockManager, Scheduler, Sequence


def drain(sched, check=None):
    steps = 0
    while sched.has_work:
        batch = sched.schedule()
        assert not batch.empty, "scheduler stalled"
        if check:
            check(batch)
        sched.update(batch, [1] * len(batch.seqs))
        steps += 1
        assert steps < 10_000
    return steps


def chunked(num_blocks=256, block_size=4, budget=8, max_num_seqs=4, **bm_kw):
    bm = BlockManager(num_blocks, block_size, **bm_kw)
    return Scheduler(bm, max_num_seqs=max_num_seqs, enable_chunked_prefill=True,
                     max_num_batched_tokens=budget)


def test_long_prompt_is_split_and_only_final_chunk_samples():
    sched = chunked(budget=8)
    seq = Sequence([0] * 20, 3)
    sched.add(seq)
    spans = []
    for _ in range(3):
        b = sched.schedule()
        spans.append(tuple(b.chunks[0][:2]))
        assert b.num_tokens <= 8
        assert b.seqs == ([seq] if b.chunks[0].final else [])
        sched.update(b, [1] * len(b.seqs))
    assert spans == [(0, 8), (8, 16), (16, 20)]
    assert seq.output == [1] and not sched.is_prefilling(seq)
    drain(sched)
    assert seq.done and sched.num_prefill_tokens == 20


def test_decode_keeps_running_while_long_prompt_prefills():
    sched = chunked(budget=8)
    short, long_ = Sequence([0] * 4, 10), Sequence([0] * 40, 2)
    sched.add(short)
    b = sched.schedule()
    sched.update(b, [1] * len(b.seqs))  # short prefilled, now decoding
    sched.add(long_)
    decoded_during_prefill = 0
    while sched.is_prefilling(long_) or long_ in sched.waiting:
        b = sched.schedule()
        assert short in b.decode  # the stall chunked prefill exists to remove
        assert b.num_tokens <= 8
        decoded_during_prefill += 1
        sched.update(b, [1] * len(b.seqs))
    assert decoded_during_prefill == -(-40 // 7)  # 7 prefill tokens/step left after 1 decode


def test_prefill_first_stalls_decode_for_comparison():
    sched = Scheduler(BlockManager(256, 4), max_num_seqs=4)
    short, long_ = Sequence([0] * 4, 10), Sequence([0] * 40, 2)
    sched.add(short)
    b = sched.schedule()
    sched.update(b, [1] * len(b.seqs))
    sched.add(long_)
    b = sched.schedule()
    assert b.prefill == [long_] and b.decode == []  # short's next token waits a whole step


def test_budget_respected_and_everything_completes():
    sched = chunked(budget=16, max_num_seqs=6)
    seqs = [Sequence([0] * n, o) for n, o in [(30, 5), (3, 20), (17, 1), (50, 8), (9, 9)]]
    for s in seqs:
        sched.add(s)

    def check(b):
        assert b.num_tokens <= 16
        assert len(b.decode) + len(b.prefill) == len({s.id for s in b.decode + b.prefill})

    drain(sched, check)
    assert all(s.done and len(s.output) == s.max_new_tokens for s in seqs)
    assert sched.num_prefill_tokens == sum(len(s.prompt) for s in seqs)
    assert sched.blocks.num_free == 256


def test_preemption_mid_prefill_restarts_cleanly():
    sched = chunked(num_blocks=8, block_size=4, budget=4, max_num_seqs=4)
    seqs = [Sequence([0] * 6, 10) for _ in range(3)]
    for s in seqs:
        sched.add(s)
    drain(sched)
    assert sched.num_preemptions > 0
    assert all(s.done and len(s.output) == 10 for s in seqs)
    assert sched.blocks.num_free == 8 and not sched._prefilled


def test_budget_smaller_than_batch_is_rejected():
    with pytest.raises(ValueError):
        Scheduler(BlockManager(16, 4), max_num_seqs=8, enable_chunked_prefill=True,
                  max_num_batched_tokens=4)


def test_preempted_partial_prefill_only_caches_blocks_it_computed():
    """If blocks were hashed at allocation, preempting a half-done prefill would leave
    never-written blocks findable in the cache, and the next hit would read garbage K/V."""
    sched = chunked(num_blocks=12, block_size=4, budget=8, max_num_seqs=2,
                    enable_prefix_caching=True)
    short, long_ = Sequence([7] * 4, 20), Sequence(list(range(100, 140)), 1)
    sched.add(short)
    b = sched.schedule()
    sched.update(b, [1] * len(b.seqs))
    sched.add(long_)
    computed = 0
    while not sched.num_preemptions:
        b = sched.schedule()
        if long_ in b.preempted:
            break
        computed = b.chunks[0].end  # long_ is the only prefill each step
        sched.update(b, [1] * len(b.seqs))
    assert long_ in sched.waiting and sched.is_prefilling(long_) is False
    assert 0 < computed < 40
    # only the full blocks its finished chunks wrote are reusable
    assert sched.blocks.uncached_tokens(long_) == 40 - (computed // 4) * 4
    drain(sched)
    assert short.done and long_.done and sched.blocks.num_free == 12


def test_non_chunked_batches_report_full_prefill_chunks():
    sched = Scheduler(BlockManager(64, 4), max_num_seqs=2)
    s = Sequence([0] * 9, 1)
    sched.add(s)
    b = sched.schedule()
    assert b.chunks == [(0, 9, True)] and b.seqs == [s] and b.num_tokens == 9
