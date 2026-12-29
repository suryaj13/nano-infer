"""Speculative decoding must give exactly the target's own greedy output, whatever the draft."""

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from nanoinfer.block_manager import BlockManager, OutOfBlocks
from nanoinfer.model import GPT, GPTConfig, load
from nanoinfer.model_runner import ModelRunner, PagedKVCache, generate_naive
from nanoinfer.qwen2 import Qwen2, Qwen2Config
from nanoinfer.sequence import Sequence
from nanoinfer.speculative import generate_speculative, layer_skip_draft

CKPT = Path(__file__).resolve().parents[1] / "models" / "tiny-shakespeare.pt"
PROMPTS = ["ROMEO:\nBut soft, what light", "First Citizen:\nWe are accounted poor",
           "KING RICHARD", "O"]


@pytest.fixture(scope="module")
def trained():
    model, tok, _ = load(str(CKPT))
    return model, tok


@pytest.mark.parametrize("n_layer", [1, 2, 3, 4])
@pytest.mark.parametrize("k", [1, 3, 6])
def test_layer_skip_matches_target_greedy(trained, n_layer, k):
    model, tok = trained
    draft = layer_skip_draft(model, n_layer)
    for text in PROMPTS:
        prompt = tok.encode(text)
        out, stats = generate_speculative(model, draft, prompt, 60, k=k, block_size=4)
        assert out == generate_naive(model, prompt, 60), (text, n_layer, k)
        assert stats.tokens == 60
        assert stats.accepted <= stats.proposed
        # every target pass after the prompt yields 1..k+1 tokens
        assert stats.target_passes - 1 >= -(-(60 - 1) // (k + 1))


def test_perfect_draft_takes_k_plus_one_per_pass(trained):
    model, tok = trained
    prompt = tok.encode(PROMPTS[0])
    out, stats = generate_speculative(model, model, prompt, 41, k=4)
    assert out == generate_naive(model, prompt, 41)
    assert stats.acceptance_rate == 1.0
    assert stats.target_passes == 1 + 40 // 5  # prompt pass, then 5 tokens per pass


def test_unrelated_draft_is_still_exact(trained):
    model, tok = trained
    torch.manual_seed(123)
    junk = GPT(GPTConfig(vocab_size=model.cfg.vocab_size, block_size=256, n_layer=1, n_head=2,
                         n_embd=16)).eval()
    prompt = tok.encode(PROMPTS[1])
    out, stats = generate_speculative(model, junk, prompt, 50, k=5, block_size=8)
    assert out == generate_naive(model, prompt, 50)
    assert stats.acceptance_rate < 0.5


def test_stop_token_ends_generation(trained):
    model, tok = trained
    prompt = tok.encode(PROMPTS[0])
    ref = generate_naive(model, prompt, 80)
    stop = ref[len(ref) // 2]  # a token the target really emits, partway in
    want = generate_naive(model, prompt, 80, stop_tokens=[stop])
    assert len(want) < 80 and want[-1] == stop
    for draft in (model, layer_skip_draft(model, 2)):
        for k in (1, 4, 8):
            out, _ = generate_speculative(model, draft, prompt, 80, k=k, stop_tokens=[stop])
            assert out == want


def test_budget_of_one_token(trained):
    model, tok = trained
    prompt = tok.encode("O")
    out, stats = generate_speculative(model, model, prompt, 1, k=4)
    assert out == generate_naive(model, prompt, 1)
    assert (stats.target_passes, stats.proposed) == (1, 0)


def test_qwen2_gqa_is_exact():
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=60, n_layer=3, n_head=4, n_kv_head=2, n_embd=32, n_inner=80)
    target = Qwen2(cfg).eval()
    g = torch.Generator().manual_seed(1)
    for k in (2, 5):
        for draft in (layer_skip_draft(target, 1), target):
            prompt = torch.randint(0, 60, (11,), generator=g).tolist()
            out, _ = generate_speculative(target, draft, prompt, 30, k=k, block_size=4)
            assert out == generate_naive(target, prompt, 30)


def test_layer_skip_shares_weights_and_leaves_target_alone(trained):
    model, _ = trained
    draft = layer_skip_draft(model, 2)
    assert len(draft.blocks) == draft.cfg.n_layer == 2
    assert len(model.blocks) == model.cfg.n_layer == 4
    assert draft.blocks[0].proj.weight.data_ptr() == model.blocks[0].proj.weight.data_ptr()
    assert draft.wte.weight.data_ptr() == model.wte.weight.data_ptr()
    with pytest.raises(ValueError):
        layer_skip_draft(model, 0)
    with pytest.raises(ValueError):
        layer_skip_draft(model, 5)


def test_bad_arguments(trained):
    model, _ = trained
    other = GPT(GPTConfig(vocab_size=model.cfg.vocab_size + 1, n_layer=1, n_head=2, n_embd=16))
    with pytest.raises(ValueError, match="vocab"):
        generate_speculative(model, other, [1, 2], 5)
    with pytest.raises(ValueError):
        generate_speculative(model, model, [1, 2], 5, k=0)
    with pytest.raises(ValueError):
        generate_speculative(model, model, [1, 2], 0)
    with pytest.raises(ValueError, match="prompt"):
        generate_speculative(model, model, [], 5)


def test_reserve_is_all_or_nothing():
    bm = BlockManager(4, 4)
    seq = Sequence(prompt=[1, 2, 3], max_new_tokens=10)
    bm.allocate(seq)
    bm.reserve(seq, 9)  # 3 blocks
    assert len(bm.tables[seq.id]) == 3
    bm.reserve(seq, 5)  # already covered: no-op
    assert len(bm.tables[seq.id]) == 3
    with pytest.raises(OutOfBlocks):
        bm.reserve(seq, 20)
    assert len(bm.tables[seq.id]) == 3 and bm.num_free == 1


def test_prefill_all_logits_rows_match_single_calls(trained):
    model, tok = trained
    tokens = tok.encode(PROMPTS[1])
    seq = Sequence(prompt=tokens, max_new_tokens=1)
    bm = BlockManager(16, 4)
    bm.allocate(seq)
    runner = ModelRunner(model, PagedKVCache(model, bm))
    runner.prefill(seq, 0, 5)
    rows = runner.prefill(seq, 5, len(tokens), all_logits=True)
    assert rows.shape == (len(tokens) - 5, model.cfg.vocab_size)
    with torch.no_grad():
        full, _ = model(torch.tensor([tokens]))
    torch.testing.assert_close(rows, full[0, 5:], atol=1e-5, rtol=1e-5)
