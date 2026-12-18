"""Stop tokens: a request ends as soon as it samples one, and gives its slot and blocks back."""

import json

import pytest

from nanoinfer import BlockManager, Scheduler, Sequence


def test_finish_reason():
    stopped, full, both = (Sequence([1], 3, stop_tokens=frozenset({7, 8})) for _ in range(3))
    for t in (5, 8):
        stopped.append(t)
    for t in (5, 5):
        full.append(t)
        both.append(t)
    assert stopped.done and stopped.finish_reason == "stop" and stopped.output == [5, 8]
    assert not full.done and full.finish_reason is None
    full.append(5)
    both.append(7)  # a stop token in the last allowed slot is still a stop
    assert (full.finish_reason, both.finish_reason) == ("length", "stop")


def test_stop_token_in_the_prompt_is_ignored():
    seq = Sequence([7, 7], 2, stop_tokens=frozenset({7}))
    seq.append(1)
    assert not seq.done


def test_stopping_early_frees_the_slot_and_blocks_for_the_next_request():
    # one slot, and a cache that holds only one request's worst case at a time
    sched = Scheduler(BlockManager(num_blocks=3, block_size=4), max_num_seqs=1)
    first = Sequence([0] * 8, 4, stop_tokens=frozenset({9}))
    second = Sequence([0] * 8, 4, stop_tokens=frozenset({9}))
    sched.add(first)
    sched.add(second)
    b = sched.schedule()
    assert b.prefill == [first]
    assert sched.update(b, [9]) == [first]
    assert sched.blocks.num_free == 3
    assert sched.schedule().prefill == [second]


# -- against Hugging Face generate() -------------------------------------------------------------

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("safetensors")

from nanoinfer.model_runner import generate_naive, serve_continuous, serve_static
from nanoinfer.qwen2 import load_qwen2, load_stop_tokens

VOCAB = 60
STOP = [11, 42]


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    """A tiny random HF Qwen2 whose generation config has two stop tokens, as HF saves it."""
    path = tmp_path_factory.mktemp("qwen2-stop")
    torch.manual_seed(0)
    hf = transformers.Qwen2ForCausalLM(transformers.Qwen2Config(
        vocab_size=VOCAB, hidden_size=32, intermediate_size=80, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
        tie_word_embeddings=True, initializer_range=0.3,
        rope_parameters={"rope_type": "default", "rope_theta": 1e6})).eval()
    hf.generation_config.eos_token_id = STOP
    hf.generation_config.pad_token_id = 0
    hf.save_pretrained(path)
    return hf, load_qwen2(path), load_stop_tokens(path)


def _requests(n=12, seed=0):
    g = torch.Generator().manual_seed(seed)

    def ints(lo, hi, k):
        return torch.randint(lo, hi, (k,), generator=g).tolist()

    prefix = ints(0, VOCAB, 16)
    return [(prefix + ints(0, VOCAB, ints(3, 20, 1)[0]), ints(15, 50, 1)[0]) for _ in range(n)]


def hf_generate(hf, prompt, n):
    ids = torch.tensor([prompt])
    out = hf.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=n, do_sample=False)
    return out[0, len(prompt):].tolist()


def check(stats, hf, reqs):
    for i, (p, n) in enumerate(reqs):
        want = hf_generate(hf, p, n)
        assert stats.outputs[i] == want, i
        assert stats.finish_reasons[i] == ("stop" if want[-1] in STOP else "length"), i
    # the workload must cover both endings, and both stop tokens, or this proves little
    assert set(stats.finish_reasons.values()) == {"stop", "length"}
    assert {o[-1] for i, o in stats.outputs.items() if stats.finish_reasons[i] == "stop"} == set(STOP)
    assert stats.tokens == sum(len(o) for o in stats.outputs.values())


@pytest.mark.parametrize("kw", [
    {}, {"enable_prefix_caching": True, "enable_chunked_prefill": True, "max_num_batched_tokens": 7},
], ids=["plain", "prefix+chunked"])
def test_continuous_matches_hf_generate_under_preemption(pair, kw):
    hf, nano, stop = pair
    reqs = _requests()
    need = max(-(-(len(p) + n) // 8) for p, n in reqs)
    stats = serve_continuous(nano, reqs, max_num_seqs=6, num_blocks=need + 3, block_size=8,
                             stop_tokens=stop, **kw)
    assert stats.preemptions > 0
    check(stats, hf, reqs)


def test_static_and_naive_match_hf_generate(pair):
    hf, nano, stop = pair
    reqs = _requests()
    stats = serve_static(nano, reqs, batch_size=4, block_size=8, stop_tokens=stop)
    check(stats, hf, reqs)
    for i, (p, n) in enumerate(reqs):
        assert generate_naive(nano, p, n, stop) == stats.outputs[i], i


@pytest.mark.parametrize("generation, config, want", [
    ({"eos_token_id": [5, 6]}, {"eos_token_id": 5}, {5, 6}),
    ({"eos_token_id": 0}, {"eos_token_id": 5}, {0}),  # id 0 is a real token, not "unset"
    ({}, {"eos_token_id": 5}, {5}),
    (None, {"eos_token_id": 5}, {5}),
    (None, {"eos_token_id": None}, set()),
], ids=["list", "zero", "not-in-generation-config", "no-generation-config", "unset"])
def test_load_stop_tokens(tmp_path, generation, config, want):
    (tmp_path / "config.json").write_text(json.dumps(config))
    if generation is not None:
        (tmp_path / "generation_config.json").write_text(json.dumps(generation))
    assert load_stop_tokens(tmp_path) == want
