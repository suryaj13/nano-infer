"""The online engine: requests join and leave mid-run, and outputs stay exact."""

import pytest

torch = pytest.importorskip("torch")

from nanoinfer import BlockManager, Scheduler, Sequence
from nanoinfer.engine import LLMEngine
from nanoinfer.model import GPT, GPTConfig
from nanoinfer.model_runner import generate_naive, serve_continuous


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
                    int(torch.randint(1, 40, (1,), generator=g))))
    return out


def _run_staggered(engine, reqs, every=3):
    """Add one request every `every` steps (and whenever idle); collect streamed tokens."""
    streamed: dict[str, list[int]] = {}
    reasons: dict[str, str] = {}
    ids, pending, step = [], list(reqs), 0
    while pending or engine.has_unfinished:
        if pending and (step % every == 0 or not engine.has_unfinished):
            ids.append(engine.add_request(*pending.pop(0)))
        for out in engine.step():
            streamed.setdefault(out.request_id, []).append(out.token)
            if out.finished:
                reasons[out.request_id] = out.finish_reason
        step += 1
    return ids, streamed, reasons


@pytest.mark.parametrize("kw", [
    {},
    {"enable_chunked_prefill": True, "max_num_batched_tokens": 16},
    {"enable_prefix_caching": True},
    {"enable_prefix_caching": True, "enable_chunked_prefill": True,
     "max_num_batched_tokens": 13},
])
def test_staggered_arrivals_match_naive(model, kw):
    reqs = _requests(10)
    engine = LLMEngine(model, max_num_seqs=4, num_blocks=64, block_size=8, **kw)
    ids, streamed, reasons = _run_staggered(engine, reqs)
    for rid, (p, n) in zip(ids, reqs, strict=True):
        assert streamed[rid] == generate_naive(model, p, n), rid
        assert reasons[rid] == "length"
    assert engine.blocks.num_free == 64
    assert engine.step() == []


def test_staggered_under_preemption_is_exact(model):
    reqs = _requests(12, seed=1)
    need = max(-(-(len(p) + n) // 8) for p, n in reqs)
    engine = LLMEngine(model, max_num_seqs=8, num_blocks=need + 2, block_size=8)
    ids, streamed, _ = _run_staggered(engine, reqs, every=1)
    assert engine.scheduler.num_preemptions > 0
    for rid, (p, n) in zip(ids, reqs, strict=True):
        assert streamed[rid] == generate_naive(model, p, n), rid


def test_all_at_once_matches_serve_continuous(model):
    reqs = _requests(9, seed=3)
    engine = LLMEngine(model, max_num_seqs=4, num_blocks=64, block_size=8)
    ids = [engine.add_request(p, n) for p, n in reqs]
    streamed: dict[str, list[int]] = {rid: [] for rid in ids}
    while engine.has_unfinished:
        for out in engine.step():
            streamed[out.request_id].append(out.token)
    ref = serve_continuous(model, reqs, max_num_seqs=4, num_blocks=64, block_size=8)
    assert [streamed[rid] for rid in ids] == [ref.outputs[i] for i in range(len(reqs))]
    assert engine.num_steps == ref.forward_passes


def test_stop_tokens_finish_early(model):
    p, _ = _requests(1, seed=4)[0]
    ref = generate_naive(model, p, 30)
    stop = ref[5]
    engine = LLMEngine(model, num_blocks=32, block_size=8, stop_tokens=[stop])
    rid = engine.add_request(p, 30)
    outs = []
    while engine.has_unfinished:
        outs += engine.step()
    toks = [o.token for o in outs]
    assert toks == ref[: ref.index(stop) + 1]
    assert outs[-1].finished and outs[-1].finish_reason == "stop"
    assert all(not o.finished for o in outs[:-1]) and {o.request_id for o in outs} == {rid}


@pytest.mark.parametrize("where", ["waiting", "prefilling", "decoding"])
def test_abort_frees_everything_and_others_stay_exact(model, where):
    reqs = _requests(4, seed=5)
    long_prompt = list(range(40))  # splits into several 8-token chunks
    engine = LLMEngine(model, max_num_seqs=2 if where == "waiting" else 4, num_blocks=64,
                       block_size=8, enable_chunked_prefill=True, max_num_batched_tokens=8)
    streamed: dict[str, list[int]] = {}

    def step():
        for out in engine.step():
            streamed.setdefault(out.request_id, []).append(out.token)

    ids = [engine.add_request(p, n) for p, n in reqs[:2]]
    victim = engine.add_request(long_prompt, 30, request_id="victim")
    step()
    seq = engine._seqs["victim"]
    if where == "waiting":
        assert seq in engine.scheduler.waiting
    elif where == "prefilling":
        while not engine.scheduler.is_prefilling(seq):
            step()
        assert not seq.output
    else:
        while engine.scheduler.is_prefilling(seq) or seq not in engine.scheduler.running:
            step()
        step()
        assert seq.output
    assert engine.abort(victim)
    assert not engine.abort(victim)  # second abort is a no-op
    assert seq not in engine.scheduler.running and seq not in engine.scheduler.waiting
    assert seq.id not in engine.blocks.tables and not engine.scheduler.is_prefilling(seq)
    assert seq.finish_reason == "abort"
    before = len(streamed.get(victim, []))
    ids += [engine.add_request(p, n) for p, n in reqs[2:]]
    while engine.has_unfinished:
        step()
    assert len(streamed.get(victim, [])) == before  # nothing more after the abort
    for rid, (p, n) in zip(ids, reqs, strict=True):
        assert streamed[rid] == generate_naive(model, p, n), rid
    assert engine.blocks.num_free == 64


def test_abort_keeps_prefix_blocks_reusable(model):
    prefix = list(range(32))
    engine = LLMEngine(model, num_blocks=32, block_size=8, enable_prefix_caching=True)
    first = engine.add_request(prefix + [1, 2], 20)
    engine.step()  # prefill writes the shared blocks
    engine.abort(first)
    second = engine.add_request(prefix + [3], 10)
    toks = []
    while engine.has_unfinished:
        toks += [o.token for o in engine.step() if o.request_id == second]
    assert engine.blocks.prefix_hit_rate > 0
    assert toks == generate_naive(model, prefix + [3], 10)


def test_bad_requests_are_refused(model):
    engine = LLMEngine(model, num_blocks=4, block_size=8)
    with pytest.raises(ValueError, match="at least one token"):
        engine.add_request([], 5)
    with pytest.raises(ValueError, match="max_new_tokens"):
        engine.add_request([1], 0)
    with pytest.raises(ValueError, match="never fit"):
        engine.add_request([1] * 30, 10)
    engine.add_request([1], 3, request_id="a")
    with pytest.raises(ValueError, match="already running"):
        engine.add_request([2], 3, request_id="a")
    assert not engine.abort("nope")
    assert not engine.has_unfinished or engine.num_waiting == 1


def test_finished_request_id_can_be_reused(model):
    engine = LLMEngine(model, num_blocks=16, block_size=8)
    engine.add_request([1, 2], 2, request_id="a")
    while engine.has_unfinished:
        engine.step()
    assert not engine.abort("a")
    engine.add_request([3], 1, request_id="a")
    assert [o.request_id for o in engine.step()] == ["a"]


def test_scheduler_abort_rejects_unknown_sequence():
    sched = Scheduler(BlockManager(num_blocks=4, block_size=4))
    with pytest.raises(ValueError, match="not scheduled"):
        sched.abort(Sequence([1], 1))
