import pytest

from nanoinfer import BlockManager, OutOfBlocks, Sequence


def seq(n_prompt, max_new=10):
    return Sequence(prompt=list(range(n_prompt)), max_new_tokens=max_new)


def test_allocate_rounds_up_to_blocks():
    bm = BlockManager(num_blocks=8, block_size=4)
    s = seq(5)
    bm.allocate(s)
    assert len(bm.tables[s.id]) == 2 and bm.num_free == 6


def test_append_slot_only_grabs_block_on_boundary():
    bm = BlockManager(num_blocks=8, block_size=4)
    s = seq(3)
    bm.allocate(s)  # 1 block, slots 0..3, positions 0..2 written by prefill
    s.append(7)  # sampled token, position 3: decode will write its K/V
    bm.append_slot(s)
    assert len(bm.tables[s.id]) == 1  # still fits in block 0
    s.append(8)  # position 4
    bm.append_slot(s)
    assert len(bm.tables[s.id]) == 2  # crossed the boundary -> new block
    bm.append_slot(s)
    assert len(bm.tables[s.id]) == 2  # idempotent: no growth without a new token


def test_slots_map_through_block_table():
    bm = BlockManager(num_blocks=4, block_size=4)
    a, b = seq(4), seq(4)
    bm.allocate(a)
    bm.allocate(b)
    assert bm.slot(b, 0) == bm.tables[b.id][0] * 4
    assert {bm.slot(a, i) for i in range(4)}.isdisjoint({bm.slot(b, i) for i in range(4)})


def test_free_returns_blocks_and_oom_raises():
    bm = BlockManager(num_blocks=2, block_size=4)
    a = seq(8)
    bm.allocate(a)
    with pytest.raises(OutOfBlocks):
        bm.allocate(seq(1))
    bm.free(a)
    assert bm.num_free == 2 and bm.utilization() == 0
