"""Per-request sampling: the filters are exact, greedy rows stay greedy next to sampled ones,
and a seeded request's tokens do not depend on what else is in its batches."""

import itertools

import pytest

torch = pytest.importorskip("torch")

from nanoinfer.engine import LLMEngine
from nanoinfer.model import GPT, GPTConfig
from nanoinfer.model_runner import generate_naive
from nanoinfer.sampling import SamplingParams, probs, sample_rows


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return GPT(GPTConfig(vocab_size=50, block_size=128, n_layer=2, n_head=2, n_embd=32)).eval()


# ---- the distribution, checked by hand -------------------------------------------------------

def test_probs_temperature_only_is_softmax():
    logits = torch.tensor([2.0, 1.0, 0.0, -1.0])
    got = probs(logits, SamplingParams(temperature=0.5))
    assert torch.allclose(got, torch.softmax(logits / 0.5, -1))


def test_top_p_keeps_the_smallest_prefix_reaching_p():
    p = torch.tensor([0.5, 0.3, 0.15, 0.05])
    logits = p.log()
    # 0.5 < 0.6, 0.5 + 0.3 >= 0.6: keep two tokens
    assert torch.allclose(probs(logits, SamplingParams(1.0, top_p=0.6)),
                          torch.tensor([0.625, 0.375, 0.0, 0.0]))
    # exactly reaching p stops there: 0.5 + 0.3 = 0.8
    assert torch.allclose(probs(logits, SamplingParams(1.0, top_p=0.8)),
                          torch.tensor([0.625, 0.375, 0.0, 0.0]), atol=1e-6)
    # a tiny p still keeps the most likely token
    assert torch.equal(probs(logits, SamplingParams(1.0, top_p=1e-6)),
                       torch.tensor([1.0, 0.0, 0.0, 0.0]))
    assert torch.allclose(probs(logits, SamplingParams(1.0, top_p=1.0)), p)


def test_top_k_then_top_p():
    p = torch.tensor([0.4, 0.3, 0.2, 0.1])
    # top-k=3 renormalises to 4/9, 3/9, 2/9; then top_p=0.7 keeps 4/9 + 3/9 = 7/9 >= 0.7
    got = probs(p.log(), SamplingParams(1.0, top_k=3, top_p=0.7))
    assert torch.allclose(got, torch.tensor([4 / 7, 3 / 7, 0.0, 0.0]))


def test_probs_rows_are_independent():
    logits = torch.randn(3, 20, generator=torch.Generator().manual_seed(1))
    sp = SamplingParams(0.8, top_k=5, top_p=0.9)
    batched = probs(logits, sp)
    for i in range(3):
        assert torch.allclose(batched[i], probs(logits[i], sp))
        assert (batched[i] > 0).sum() <= 5


def test_sampled_frequencies_match_the_distribution():
    logits = torch.tensor([1.0, 0.5, 0.0, -0.5, -3.0])
    sp = SamplingParams(0.9, top_p=0.85)
    want = probs(logits, sp)
    g = torch.Generator().manual_seed(0)
    n = 20000
    counts = torch.zeros(5)
    for _ in range(n // 100):
        rows = logits.expand(100, 5)
        for t in sample_rows(rows, [sp] * 100, [None] * 100, g):
            counts[t] += 1
    freq = counts / n
    assert torch.all(freq[want == 0] == 0)  # filtered tokens are never drawn
    assert torch.allclose(freq, want, atol=0.015)


@pytest.mark.parametrize("kw,needle", [
    ({"temperature": -0.1}, "temperature"), ({"top_k": 0}, "top_k"),
    ({"top_p": 0.0}, "top_p"), ({"top_p": 1.01}, "top_p"),
])
def test_invalid_params_raise(kw, needle):
    with pytest.raises(ValueError, match=needle):
        SamplingParams(**kw)


def test_greedy_has_no_distribution_or_generator():
    with pytest.raises(ValueError):
        probs(torch.zeros(3), SamplingParams())
    assert SamplingParams(seed=3).generator("cpu") is None


def test_sample_rows_checks_lengths():
    with pytest.raises(ValueError, match="rows"):
        sample_rows(torch.zeros(2, 4), [SamplingParams()], [None], torch.Generator())


# ---- inside the engine -----------------------------------------------------------------------

def _drain(engine):
    out: dict[str, list[int]] = {}
    while engine.has_unfinished:
        for o in engine.step():
            out.setdefault(o.request_id, []).append(o.token)
    return out


def test_greedy_requests_stay_exact_next_to_sampled_ones(model):
    g = torch.Generator().manual_seed(3)
    prompts = [torch.randint(0, 50, (int(torch.randint(3, 30, (1,), generator=g)),),
                             generator=g).tolist() for _ in range(8)]
    engine = LLMEngine(model, max_num_seqs=8, num_blocks=64, block_size=8)
    hot = SamplingParams(temperature=1.3, top_p=0.9)
    ids = [engine.add_request(p, 20, sampling=None if i % 2 == 0 else hot)
           for i, p in enumerate(prompts)]
    out = _drain(engine)
    for i, (rid, p) in enumerate(zip(ids, prompts, strict=True)):
        if i % 2 == 0:
            assert out[rid] == generate_naive(model, p, 20)
        assert len(out[rid]) == 20
    assert any(out[ids[i]] != generate_naive(model, prompts[i], 20) for i in (1, 3, 5, 7))


@pytest.mark.parametrize("kw", [
    {"max_num_seqs": 1, "num_blocks": 64},
    {"max_num_seqs": 8, "num_blocks": 64},
    # tight cache: forces preemption and recompute mid-generation
    {"max_num_seqs": 8, "num_blocks": 10},
    {"max_num_seqs": 4, "num_blocks": 64, "enable_chunked_prefill": True,
     "max_num_batched_tokens": 7},
    {"max_num_seqs": 8, "num_blocks": 64, "enable_prefix_caching": True},
])
def test_seeded_request_ignores_its_batch(model, kw):
    """The same seeded request gives the same tokens alone, in a crowd, and under preemption."""
    prompt, sp = [5, 9, 2, 33, 1], SamplingParams(temperature=1.1, top_k=20, top_p=0.95, seed=42)
    alone = LLMEngine(model, max_num_seqs=1, num_blocks=64, block_size=8)
    rid = alone.add_request(prompt, 30, sampling=sp)
    ref = _drain(alone)[rid]

    engine = LLMEngine(model, block_size=8, temperature=0.9, seed=5, **kw)
    others = [engine.add_request([i + 1, i + 2, i + 3] * (i + 1), 25) for i in range(4)]
    rid = engine.add_request(prompt, 30, sampling=sp)
    others += [engine.add_request([7, i], 25, sampling=SamplingParams(1.0, seed=i))
               for i in range(3)]
    out = _drain(engine)
    assert out[rid] == ref
    assert len(out) == 8 and all(len(out[o]) == 25 for o in others)
    assert engine.blocks.num_free == engine.blocks.num_blocks
    if kw["num_blocks"] == 10:
        assert engine.scheduler.num_preemptions > 0


def test_different_seeds_differ_and_same_seed_repeats(model):
    runs = {}
    for seed, rep in itertools.product((1, 2), (0, 1)):
        e = LLMEngine(model, num_blocks=64, block_size=8)
        rid = e.add_request([3, 4, 5], 30, sampling=SamplingParams(1.5, seed=seed))
        runs[seed, rep] = _drain(e)[rid]
    assert runs[1, 0] == runs[1, 1] and runs[2, 0] == runs[2, 1]
    assert runs[1, 0] != runs[2, 0]


def test_add_request_rejects_a_non_params_object(model):
    e = LLMEngine(model, num_blocks=16, block_size=8)
    with pytest.raises(TypeError, match="SamplingParams"):
        e.add_request([1, 2], 4, sampling={"temperature": 1.0})
    assert not e.has_unfinished


@pytest.mark.parametrize("temperature,top_p", [(0.7, 0.9), (1.0, 0.5), (3.0, 0.99)])
def test_top_p_shortcut_matches_a_full_sort(temperature, top_p):
    """Large vocab: the top-k shortcut and the full-sort fallback keep the same tokens as a
    plain sort (temperature 3 flattens the distribution so the shortcut has to fall back)."""
    logits = torch.randn(4, 5000, generator=torch.Generator().manual_seed(2)) * 3
    got = probs(logits, SamplingParams(temperature, top_p=top_p))
    p = torch.softmax(logits / temperature, -1)
    sp, idx = p.sort(-1, descending=True)
    sp = sp.masked_fill(sp.cumsum(-1) - sp >= top_p, 0.0)
    want = torch.zeros_like(p).scatter(-1, idx, sp)
    want = want / want.sum(-1, keepdim=True)
    assert torch.allclose(got, want, atol=1e-6)
    assert torch.equal(got > 0, want > 0)
