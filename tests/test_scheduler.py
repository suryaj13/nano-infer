from nanoinfer import BlockManager, Scheduler, Sequence
from nanoinfer.simulate import run_continuous, run_static, workload


def drain(sched):
    steps = 0
    while sched.has_work:
        batch = sched.schedule()
        assert batch.seqs, "scheduler stalled"
        sched.update(batch, [1] * len(batch.seqs))
        steps += 1
        assert steps < 10_000
    return steps


def test_finished_seqs_leave_and_new_ones_join():
    sched = Scheduler(BlockManager(64, 4), max_num_seqs=2)
    short, long_, late = (Sequence([0] * 4, 1), Sequence([0] * 4, 6), Sequence([0] * 4, 2))
    for s in (short, long_, late):
        sched.add(s)
    b = sched.schedule()
    assert b.prefill == [short, long_]
    sched.update(b, [1, 1])  # prefill emits first token; short is done
    assert short.done and late in sched.waiting
    b = sched.schedule()
    assert b.prefill == [late]  # joined mid-flight, no waiting for long_
    drain(sched)
    assert all(s.done for s in (short, long_, late))


def test_preemption_under_memory_pressure_still_completes():
    sched = Scheduler(BlockManager(num_blocks=6, block_size=4), max_num_seqs=4)
    seqs = [Sequence([0] * 4, 12) for _ in range(3)]
    for s in seqs:
        sched.add(s)
    drain(sched)
    assert all(s.done and len(s.output) == 12 for s in seqs)
    assert sched.num_preemptions > 0
    assert sched.blocks.num_free == 6  # nothing leaked


def test_continuous_beats_static_on_long_tailed_workload():
    reqs = workload(200, seed=1)
    static = run_static(reqs, 16)
    cont = run_continuous(reqs, 16, num_blocks=4096)
    assert cont.tokens_generated == static.tokens_generated
    assert cont.steps < static.steps
