"""The engine must follow the model's device. CI has no GPU, so the model goes on PyTorch's meta
device instead: meta tensors have shapes but no data, and any op that mixes one with a CPU tensor
raises, which is the same mistake that breaks (or silently slows) a CUDA run. A forward pass that
comes out on meta proves the runner made nothing on the CPU along the way."""

import pytest

torch = pytest.importorskip("torch")

from nanoinfer import BlockManager
from nanoinfer.model import GPT, GPTConfig
from nanoinfer.model_runner import ModelRunner, PagedKVCache, serve_continuous
from nanoinfer.qwen2 import Qwen2, Qwen2Config
from nanoinfer.sequence import Sequence

VOCAB = 60


def make(kind: str, device: str = "cpu"):
    torch.manual_seed(0)
    with torch.device(device):
        if kind == "qwen2":  # GQA: 4 query heads over 2 K/V heads
            return Qwen2(Qwen2Config(vocab_size=VOCAB, n_layer=2, n_head=4, n_kv_head=2,
                                     n_embd=32, n_inner=80)).eval()
        return GPT(GPTConfig(vocab_size=VOCAB, block_size=64, n_layer=2, n_head=2,
                             n_embd=32)).eval()


@pytest.mark.parametrize("kind", ["qwen2", "gpt"])
def test_every_runner_path_stays_on_the_model_device(kind):
    model = make(kind, "meta")
    bm = BlockManager(16, 4)
    runner = ModelRunner(model, PagedKVCache(model, bm))
    assert runner.cache.k[0].device.type == "meta"
    a, b = Sequence(prompt=list(range(9)), max_new_tokens=4), Sequence(prompt=[1, 2, 3],
                                                                      max_new_tokens=4)
    for s in (a, b):
        bm.allocate(s)
    assert runner.prefill(a, 0, 5).device.type == "meta"  # first chunk
    assert runner.prefill(a, 5, 9).device.type == "meta"  # later chunk: attends over the cache
    assert runner.prefill(b).device.type == "meta"
    for s in (a, b):  # give both a generated token so decode has ragged lengths to pad
        s.append(7)
        bm.append_slot(s)
    logits = runner.decode([a, b])
    assert logits.device.type == "meta" and logits.shape == (2, VOCAB)


def test_cache_on_another_device_is_refused():
    model = make("qwen2")
    cache = PagedKVCache(make("qwen2", "meta"), BlockManager(4, 4))
    with pytest.raises(ValueError, match="KV cache is on meta"):
        ModelRunner(model, cache)


def test_seeded_sampling_is_reproducible():
    """The RNG is made lazily on the model's device; same seed, same tokens."""
    model = make("qwen2")
    reqs = [([1, 2, 3, 4], 12), ([5, 6], 9)]

    def run(seed):
        return serve_continuous(model, reqs, num_blocks=16, block_size=4, temperature=20.0,
                                top_k=20, seed=seed).outputs

    assert run(3) == run(3)
    assert run(3) != run(4)


@pytest.mark.parametrize("kind", ["qwen2", "gpt"])
def test_fixed_shape_decode_stays_on_the_model_device(kind):
    from nanoinfer.cuda_graph import DecodeGraphs

    model = make(kind, "meta")
    bm = BlockManager(16, 4)
    graphs = DecodeGraphs(model, PagedKVCache(model, bm, pad_slot=True), 20, (1, 4))
    seqs = [Sequence(prompt=[1, 2, 3], max_new_tokens=4), Sequence(prompt=[4] * 9,
                                                                   max_new_tokens=4)]
    for s in seqs:
        bm.allocate(s)
    logits = graphs.run(seqs)  # 2 rows padded into the size-4 bucket
    assert logits.device.type == "meta" and logits.shape == (2, VOCAB)
    assert all(t.device.type == "meta" for t in graphs.bufs[4].values())
