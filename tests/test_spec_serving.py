"""Speculative decoding inside the batched scheduler (`serve_speculative`).

Greedy output must equal the target served alone, under every scheduler feature; sampled
output must follow the target's distribution.
"""

import random
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from nanoinfer.block_manager import BlockManager
from nanoinfer.model import GPT, GPTConfig, load
from nanoinfer.model_runner import ModelRunner, PagedKVCache, serve_continuous
from nanoinfer.qwen2 import Qwen2, Qwen2Config
from nanoinfer.scheduler import Batch, Scheduler
from nanoinfer.sequence import Sequence
from nanoinfer.speculative import layer_skip_draft, serve_speculative

CKPT = Path(__file__).resolve().parents[1] / "models" / "tiny-shakespeare.pt"
TEXT = ("ROMEO:\nBut soft, what light through yonder window breaks? It is the east, and "
        "Juliet is the sun. First Citizen:\nWe are accounted poor citizens, the patricians "
        "good. KING RICHARD:\nNow is the winter of our discontent.")


@pytest.fixture(scope="module")
def trained():
    model, tok, _ = load(str(CKPT))
    return model, tok


def _requests(tok, n, seed=0, lo=4, hi=40):
    """`n` prompts cut from TEXT, each with its own token budget."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        start = rng.randrange(len(TEXT) - 30)
        prompt = tok.encode(TEXT[start: start + rng.randint(1, 30)])
        out.append((prompt, rng.randint(lo, hi)))
    return out


def _check_same(target, draft, reqs, **kw):
    sampling_free = {k: v for k, v in kw.items() if k != "k"}
    ref = serve_continuous(target, reqs, **sampling_free)
    got = serve_speculative(target, draft, reqs, **kw)
    assert got.outputs == ref.outputs
    assert got.finish_reasons == ref.finish_reasons
    assert got.tokens == ref.tokens
    return got


@pytest.mark.parametrize("n_layer", [1, 3])
@pytest.mark.parametrize("k", [1, 3, 6])
def test_greedy_matches_target_alone(trained, n_layer, k):
    model, tok = trained
    st = _check_same(model, layer_skip_draft(model, n_layer), _requests(tok, 12),
                     k=k, max_num_seqs=5, block_size=4)
    assert 0 < st.accepted <= st.proposed
    assert st.tokens_per_decode_row > 1.0


def test_perfect_draft_takes_k_plus_one_per_step(trained):
    model, tok = trained
    # budgets of 1 + 5m tokens: after the prefill token, every step can take all k+1 = 5
    reqs = [(p, 1 + 5 * (i % 4 + 1)) for i, (p, _) in enumerate(_requests(tok, 8, seed=1))]
    st = _check_same(model, model, reqs, k=4, max_num_seqs=8)
    assert st.acceptance_rate == 1.0
    assert st.tokens_per_decode_row == 5.0


def test_unrelated_draft_is_still_exact(trained):
    model, tok = trained
    torch.manual_seed(5)
    junk = GPT(GPTConfig(vocab_size=model.cfg.vocab_size, block_size=256, n_layer=1, n_head=2,
                         n_embd=16)).eval()
    st = _check_same(model, junk, _requests(tok, 10, seed=2), k=4, max_num_seqs=4)
    assert st.acceptance_rate < 0.5


def test_exact_under_preemption(trained):
    model, tok = trained
    reqs = _requests(tok, 10, seed=3, lo=30, hi=60)
    st = _check_same(model, layer_skip_draft(model, 2), reqs, k=4, max_num_seqs=8,
                     num_blocks=40, block_size=4)
    assert st.preemptions > 0


def test_exact_with_chunked_prefill_and_prefix_caching(trained):
    model, tok = trained
    shared = tok.encode(TEXT[:40])
    reqs = [(shared + p, n) for p, n in _requests(tok, 8, seed=4)]
    st = _check_same(model, layer_skip_draft(model, 2), reqs, k=3, max_num_seqs=4,
                     block_size=4, enable_prefix_caching=True, enable_chunked_prefill=True,
                     max_num_batched_tokens=24)
    assert st.prefix_hit_rate > 0


def test_exact_with_stop_tokens(trained):
    model, tok = trained
    stop = tok.encode("e")  # common enough that most requests stop early
    for draft in (model, layer_skip_draft(model, 2)):
        st = _check_same(model, draft, _requests(tok, 10, seed=5, lo=20, hi=50), k=4,
                         max_num_seqs=6, stop_tokens=stop)
        assert "stop" in st.finish_reasons.values()


def test_qwen2_gqa_is_exact():
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=60, n_layer=3, n_head=4, n_kv_head=2, n_embd=32, n_inner=80)
    target = Qwen2(cfg).eval()
    g = torch.Generator().manual_seed(1)
    reqs = [(torch.randint(0, 60, (int(n),), generator=g).tolist(), 20)
            for n in torch.randint(1, 15, (6,), generator=g)]
    for draft in (layer_skip_draft(target, 1), target):
        _check_same(target, draft, reqs, k=3, max_num_seqs=3, block_size=4)


def test_extend_rows_match_single_prefills(trained):
    model, tok = trained
    seqs = [Sequence(prompt=tok.encode(t), max_new_tokens=1)
            for t in ("ROMEO:\nBut soft", "KING RICHARD:", "O")]
    starts = [5, 2, 0]
    bm = BlockManager(32, 4)
    for s in seqs:
        bm.allocate(s)
    runner = ModelRunner(model, PagedKVCache(model, bm))
    for s, st in zip(seqs, starts):
        if st:
            runner.prefill(s, 0, st)
    rows = runner.extend(seqs, starts)
    for s, st, r in zip(seqs, starts, rows):
        with torch.no_grad():
            full, _ = model(torch.tensor([s.tokens]))
        torch.testing.assert_close(r, full[0, st:], atol=1e-5, rtol=1e-5)
    with pytest.raises(ValueError, match="starts"):
        runner.extend(seqs[:1], [seqs[0].num_tokens])
    with pytest.raises(ValueError):
        runner.extend(seqs, starts[:2])


# -- sampled ------------------------------------------------------------------------------

def _peaked_gpt(seed: int, vocab: int = 5) -> GPT:
    torch.manual_seed(seed)
    m = GPT(GPTConfig(vocab_size=vocab, block_size=32, n_layer=1, n_head=2, n_embd=16)).eval()
    with torch.no_grad():
        m.wte.weight.mul_(6)
    return m


def _sequence_probs(model, prompt, n, temperature):
    import itertools

    out = {}
    with torch.no_grad():
        for cont in itertools.product(range(model.cfg.vocab_size), repeat=n):
            pr, ids = 1.0, list(prompt)
            for x in cont:
                logits = model(torch.tensor([ids]))[0][0, -1]
                pr *= torch.softmax(logits / temperature, -1)[x].item()
                ids.append(x)
            out[cont] = pr
    return out


def _chi2(counts, probs, n):
    return sum((counts.get(s, 0) - n * p) ** 2 / (n * p) for s, p in probs.items() if p > 0)


def test_sampled_batch_follows_the_target_distribution():
    """3,000 copies of one prompt in one batched run: every row's 3 tokens ~ the target."""
    target, draft = _peaked_gpt(0), _peaked_gpt(1)
    prompt, n, temp, runs = [1, 2], 3, 1.0, 3000
    pt = _sequence_probs(target, prompt, n, temp)
    pd = _sequence_probs(draft, prompt, n, temp)
    st = serve_speculative(target, draft, [(prompt, n)] * runs, k=2, max_num_seqs=500,
                           num_blocks=2000, block_size=4, temperature=temp, seed=0)
    counts = {}
    for out in st.outputs.values():
        counts[tuple(out)] = counts.get(tuple(out), 0) + 1
    assert 0 < st.accepted < st.proposed
    # 125 outcomes -> 124 degrees of freedom; 176 is the 0.1% critical value
    assert _chi2(counts, pt, runs) < 176
    assert _chi2(counts, pd, runs) > 500


def test_sampled_is_seeded_and_top_k_one_is_greedy(trained):
    model, tok = trained
    reqs = _requests(tok, 6, seed=6)
    draft = layer_skip_draft(model, 2)
    a = serve_speculative(model, draft, reqs, k=3, temperature=1.0, seed=7).outputs
    b = serve_speculative(model, draft, reqs, k=3, temperature=1.0, seed=7).outputs
    c = serve_speculative(model, draft, reqs, k=3, temperature=1.0, seed=8).outputs
    assert a == b and a != c
    top1 = serve_speculative(model, draft, reqs, k=3, temperature=1.0, top_k=1).outputs
    assert top1 == serve_continuous(model, reqs).outputs


def test_bad_arguments(trained):
    model, _ = trained
    other = GPT(GPTConfig(vocab_size=model.cfg.vocab_size + 1, n_layer=1, n_head=2, n_embd=16))
    with pytest.raises(ValueError, match="vocab"):
        serve_speculative(model, other, [([1, 2], 5)])
    with pytest.raises(ValueError, match="k must"):
        serve_speculative(model, model, [([1, 2], 5)], k=0)
    with pytest.raises(ValueError, match="top_k"):
        serve_speculative(model, model, [([1, 2], 5)], temperature=1.0, top_k=0)


# -- scheduler lookahead ------------------------------------------------------------------

def test_lookahead_reserves_slots_for_guesses_capped_at_the_budget():
    bm = BlockManager(16, 4)
    sched = Scheduler(bm, num_lookahead_slots=5)
    long_, short = Sequence([1, 2, 3], 20), Sequence([1, 2, 3], 3)
    for s in (long_, short):
        sched.add(s)
    batch = sched.schedule()  # prefill
    sched.update(batch, [7, 7])
    batch = sched.schedule()  # decode
    assert batch.decode == [long_, short]
    assert sched.lookahead(long_) == 5 and sched.lookahead(short) == 1  # 2 tokens left: 1 guess
    assert len(bm.tables[long_.id]) == bm.blocks_needed(4 + 5)
    assert len(bm.tables[short.id]) == bm.blocks_needed(4 + 1)


def test_lookahead_preempts_when_guess_slots_do_not_fit():
    bm = BlockManager(4, 4)
    sched = Scheduler(bm, num_lookahead_slots=4)
    a, b = Sequence([1] * 3, 10), Sequence([2] * 3, 10)
    for s in (a, b):
        sched.add(s)
    sched.update(sched.schedule(), [5, 5])
    batch = sched.schedule()  # each wants 4 + 4 = 8 slots = 2 blocks; 4 blocks in total
    assert batch.decode == [a, b] and not batch.preempted
    sched.update_multi(batch, [[5, 5, 5], [5]])  # a now has 7 tokens and wants 11 slots
    batch = sched.schedule()
    assert batch.decode == [a] and batch.preempted == [b]


def test_lookahead_counts_against_chunked_budget():
    with pytest.raises(ValueError, match="lookahead"):
        Scheduler(BlockManager(8, 4), max_num_seqs=8, enable_chunked_prefill=True,
                  max_num_batched_tokens=16, num_lookahead_slots=2)
    with pytest.raises(ValueError):
        Scheduler(BlockManager(8, 4), num_lookahead_slots=-1)


def test_update_multi_stops_at_stop_token_and_length():
    bm = BlockManager(8, 4)
    sched = Scheduler(bm)
    a = Sequence([1, 2], 10, stop_tokens=frozenset({9}))
    b = Sequence([1, 2], 3)
    for s in (a, b):
        sched.add(s)
    sched.update(sched.schedule(), [4, 4])
    batch = sched.schedule()
    done = sched.update_multi(batch, [[5, 9, 6], [5, 6, 7, 8]])
    assert a.output == [4, 5, 9] and a.finish_reason == "stop"
    assert b.output == [4, 5, 6] and b.finish_reason == "length"
    assert done == [a, b] and not sched.has_work and bm.num_free == 8
    with pytest.raises(ValueError, match="no token"):
        sched.update_multi(Batch(decode=[Sequence([1], 2)]), [[]])
