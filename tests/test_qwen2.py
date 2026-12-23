"""Qwen2 must match Hugging Face's implementation, both as a plain forward pass and when served
through the paged KV cache. Checkpoints are tiny, randomly initialised and written by HF itself,
so nothing is downloaded."""

import json

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("safetensors")

from nanoinfer import BlockManager
from nanoinfer.model_runner import PagedKVCache, generate_naive, serve_continuous, serve_static
from nanoinfer.qwen2 import Qwen2, Qwen2Config, hf_to_nano, load_qwen2

VOCAB = 60


def make_checkpoint(path, shard_size="5GB", **overrides):
    """Write a small random HF Qwen2 (4 query heads sharing 2 K/V heads); returns the HF model."""
    torch.manual_seed(0)
    cfg = {"vocab_size": VOCAB, "hidden_size": 32, "intermediate_size": 80,
           "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
           "max_position_embeddings": 256, "tie_word_embeddings": True, "initializer_range": 0.3,
           "rope_parameters": {"rope_type": "default", "rope_theta": 1e6}}
    hf = transformers.Qwen2ForCausalLM(transformers.Qwen2Config(**(cfg | overrides))).eval()
    hf.save_pretrained(path, max_shard_size=shard_size)
    return hf


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    path = tmp_path_factory.mktemp("qwen2")
    return make_checkpoint(path), load_qwen2(path)


def edit_config(path, **changes):
    cfg = json.loads((path / "config.json").read_text())
    for k, v in changes.items():
        if v is None:
            cfg.pop(k, None)
        else:
            cfg[k] = v
    (path / "config.json").write_text(json.dumps(cfg))


def hf_greedy(hf, prompt, n):
    """Greedy tokens from HF recomputing the full sequence: shares no code with nano-infer."""
    ids = list(prompt)
    with torch.no_grad():
        for _ in range(n):
            ids.append(int(hf(torch.tensor([ids])).logits[0, -1].argmax()))
    return ids[len(prompt):]


def assert_same_logits(hf, nano):
    ids = torch.randint(0, VOCAB, (2, 70), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        torch.testing.assert_close(nano(ids)[0], hf(ids).logits, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("overrides", [
    {}, {"tie_word_embeddings": False}, {"num_key_value_heads": 1}, {"num_key_value_heads": 4},
], ids=["tied-gqa", "untied", "multi-query", "one-kv-head-per-query"])
def test_logits_match_hf(tmp_path, overrides):
    hf = make_checkpoint(tmp_path, **overrides)
    assert_same_logits(hf, load_qwen2(tmp_path))


def test_sharded_checkpoint(tmp_path):
    hf = make_checkpoint(tmp_path, shard_size="20KB")
    assert len(list(tmp_path.glob("*.safetensors"))) > 1
    assert_same_logits(hf, load_qwen2(tmp_path))


def test_top_level_rope_theta(tmp_path):
    # the layout of the published Qwen2.5 configs, from before transformers 5
    hf = make_checkpoint(tmp_path)
    edit_config(tmp_path, rope_parameters=None, rope_theta=1e6)
    assert_same_logits(hf, load_qwen2(tmp_path))


def _requests(n=8, seed=0, shared=0):
    g = torch.Generator().manual_seed(seed)

    def ints(lo, hi, k):
        return torch.randint(lo, hi, (k,), generator=g).tolist()

    prefix = ints(0, VOCAB, shared)
    return [(prefix + ints(0, VOCAB, ints(3, 30, 1)[0]), ints(10, 40, 1)[0]) for _ in range(n)]


@pytest.mark.parametrize("kw", [
    {}, {"enable_chunked_prefill": True, "max_num_batched_tokens": 7},
    {"enable_prefix_caching": True},
    {"enable_prefix_caching": True, "enable_chunked_prefill": True, "max_num_batched_tokens": 7},
], ids=["plain", "chunked", "prefix", "prefix+chunked"])
def test_paged_serving_matches_hf_greedy_under_preemption(pair, kw):
    hf, nano = pair
    reqs = _requests(shared=20)
    need = max(-(-(len(p) + n) // 8) for p, n in reqs)
    stats = serve_continuous(nano, reqs, max_num_seqs=6, num_blocks=need + 3, block_size=8, **kw)
    assert stats.preemptions > 0
    if "enable_prefix_caching" in kw:
        assert stats.prefix_hit_rate > 0
    for i, (p, n) in enumerate(reqs):
        assert stats.outputs[i] == hf_greedy(hf, p, n), i
    # guard against a degenerate model that would pass by repeating one token
    assert len({t for out in stats.outputs.values() for t in out}) > 10


def test_static_and_naive_match_hf(pair):
    hf, nano = pair
    reqs = _requests(5, seed=2)
    stats = serve_static(nano, reqs, batch_size=3, block_size=8)
    for i, (p, n) in enumerate(reqs):
        assert stats.outputs[i] == generate_naive(nano, p, n) == hf_greedy(hf, p, n), i


def test_cache_stores_only_kv_heads_in_the_model_dtype(tmp_path):
    make_checkpoint(tmp_path)
    nano = load_qwen2(tmp_path, dtype=torch.bfloat16)
    cache = PagedKVCache(nano, BlockManager(4, 8))
    assert cache.k[0].shape == cache.v[0].shape == (32, 2, 8)  # 2 K/V heads, not 4
    assert cache.k[0].dtype == torch.bfloat16
    stats = serve_continuous(nano, _requests(3), num_blocks=64, block_size=8)
    assert stats.tokens == sum(n for _, n in _requests(3))


def test_default_config_has_the_parameters_of_qwen2_5_0_5b():
    """Same names and shapes as HF's model at full size, without allocating it."""
    c = Qwen2Config()
    with torch.device("meta"):
        nano = Qwen2(c)
        hf = transformers.Qwen2ForCausalLM(transformers.Qwen2Config(
            vocab_size=c.vocab_size, hidden_size=c.n_embd, intermediate_size=c.n_inner,
            num_hidden_layers=c.n_layer, num_attention_heads=c.n_head,
            num_key_value_heads=c.n_kv_head, tie_word_embeddings=True))
    want = {hf_to_nano(k): p.shape for k, p in hf.named_parameters()}
    assert {k: p.shape for k, p in nano.named_parameters()} == want
    assert sum(p.numel() for p in nano.parameters()) == 494_032_768


@pytest.mark.parametrize("change, message", [
    ({"model_type": "llama"}, "model_type"),
    ({"hidden_act": "gelu"}, "hidden_act"),
    ({"use_sliding_window": True}, "sliding"),
    ({"rope_parameters": {"rope_type": "yarn", "rope_theta": 1e6}}, "rope type"),
    ({"rope_parameters": None, "rope_theta": 1e6, "rope_scaling": {"type": "linear"}}, "rope type"),
    ({"rope_parameters": None}, "rope_theta"),
    ({"num_key_value_heads": 3}, "head layout"),
])
def test_unsupported_configs_are_refused(tmp_path, change, message):
    make_checkpoint(tmp_path)
    edit_config(tmp_path, **change)
    with pytest.raises(ValueError, match=message):
        load_qwen2(tmp_path)


def test_incomplete_or_unknown_weights_are_refused(tmp_path):
    from safetensors.torch import load_file, save_file

    make_checkpoint(tmp_path)
    good = load_file(tmp_path / "model.safetensors")
    name = "model.layers.1.self_attn.k_proj.bias"
    save_file({k: t for k, t in good.items() if k != name}, tmp_path / "model.safetensors")
    with pytest.raises(RuntimeError, match=r"blocks\.1\.k\.bias"):
        load_qwen2(tmp_path)
    save_file(good | {"model.layers.0.self_attn.q_norm.weight": torch.ones(8)},
              tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="q_norm"):
        load_qwen2(tmp_path)


@pytest.mark.parametrize("key", ["dtype", "torch_dtype"])
def test_auto_dtype_reads_the_checkpoint(tmp_path, key):
    # transformers 5 writes `dtype`; the published Qwen2.5 configs say `torch_dtype: bfloat16`
    make_checkpoint(tmp_path)
    edit_config(tmp_path, **({"dtype": None, "torch_dtype": None} | {key: "bfloat16"}))
    nano = load_qwen2(tmp_path, dtype="auto")
    assert {p.dtype for p in nano.parameters()} == {torch.bfloat16}
    edit_config(tmp_path, dtype=None, torch_dtype=None)
    assert load_qwen2(tmp_path, dtype="auto").wte.weight.dtype == torch.float32  # HF's default


@pytest.mark.parametrize("dtype, message", [
    ("auto", "checkpoint dtype 'int8'"), ("bf16", "'auto'"), (torch.int8, "floating"),
])
def test_bad_dtypes_are_refused(tmp_path, dtype, message):
    make_checkpoint(tmp_path)
    edit_config(tmp_path, dtype="int8", torch_dtype=None)
    with pytest.raises(ValueError, match=message):
        load_qwen2(tmp_path, dtype=dtype)


def test_bf16_is_as_close_to_fp32_as_hf_bf16_is(tmp_path):
    """bf16 can't match fp32 exactly, so the bar is HF's own bf16 error against its fp32."""
    hf = make_checkpoint(tmp_path)
    nano = load_qwen2(tmp_path, dtype=torch.bfloat16)
    ids = torch.randint(0, VOCAB, (2, 70), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        ref = hf(ids).logits
        hf_err = (hf.to(torch.bfloat16)(ids).logits.float() - ref).abs().mean()
        nano_err = (nano(ids)[0].float() - ref).abs().mean()
    assert nano_err <= 1.25 * hf_err


def test_load_onto_meta_is_refused(tmp_path):
    make_checkpoint(tmp_path)
    with pytest.raises(ValueError, match="real device"):
        load_qwen2(tmp_path, device="meta")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_cuda_serving_matches_cpu(tmp_path):
    make_checkpoint(tmp_path)
    cpu, gpu = load_qwen2(tmp_path), load_qwen2(tmp_path, device="cuda")
    assert gpu.wte.weight.is_cuda
    reqs = _requests(6, shared=10)
    kw = {"num_blocks": 64, "block_size": 8, "enable_prefix_caching": True}
    assert serve_continuous(gpu, reqs, **kw).outputs == serve_continuous(cpu, reqs, **kw).outputs
