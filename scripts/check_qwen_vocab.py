"""Check the tokenizer against Hugging Face's on Qwen's real 151,643-token vocabulary.

The vocabulary ships inside an old PyPI release, so this works without access to Hugging Face:

    pip download dashscope==1.20.0 --no-deps -d /tmp/qwen
    unzip /tmp/qwen/*.whl dashscope/resources/qwen.tiktoken -d /tmp/qwen
    pip install -e ".[hf]" transformers
    python scripts/check_qwen_vocab.py /tmp/qwen/dashscope/resources/qwen.tiktoken

It encodes every text file tracked in this repo, then random strings and random token ids, then
random conversations through Qwen2.5's chat template (the copy in tests/data).
"""

import argparse
import base64
import random
import shutil
import subprocess
import tempfile
import unicodedata
from itertools import pairwise
from pathlib import Path

from transformers import Qwen2Tokenizer

from nanoinfer.chat import ROLES, load_chat_format
from nanoinfer.tokenizer import BYTE_TO_SYMBOL, StreamDecoder, load_tokenizer

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = ROOT / "tests" / "data" / "qwen2.5_chat_template.jinja"


def merges_from_ranks(ranks: dict[bytes, int]) -> list[tuple[bytes, bytes]]:
    """tiktoken files list tokens in merge order without saying what was merged. The pair behind a
    token is what BPE leaves of it when only earlier merges are allowed."""
    merges = []
    for token, rank in sorted(ranks.items(), key=lambda kv: kv[1]):
        if len(token) == 1:
            continue
        parts = [bytes([b]) for b in token]
        while len(parts) > 2:
            joined = [ranks.get(a + b, rank) for a, b in pairwise(parts)]
            i = min(range(len(joined)), key=joined.__getitem__)
            if joined[i] >= rank:
                raise ValueError(f"token {rank} is not the merge of two earlier tokens")
            parts[i:i + 2] = [parts[i] + parts[i + 1]]
        merges.append(tuple(parts))
    return merges


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("vocab", type=Path, help="path to qwen.tiktoken")
    ap.add_argument("--fuzz", type=int, default=100_000)
    ap.add_argument("--chats", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    lines = args.vocab.read_bytes().split(b"\n")
    ranks = {base64.b64decode(t): int(r) for t, r in (ln.split() for ln in lines if ln)}

    def spell(token: bytes) -> str:
        return "".join(BYTE_TO_SYMBOL[b] for b in token)

    hf = Qwen2Tokenizer(vocab={spell(t): r for t, r in ranks.items()},
                        merges=[(spell(a), spell(b)) for a, b in merges_from_ranks(ranks)])
    hf.add_special_tokens({"additional_special_tokens": ["<|im_start|>", "<|im_end|>"]})
    hf_chat, hf = hf, hf.backend_tokenizer
    hf_chat.chat_template = TEMPLATE.read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory() as tmp:
        hf.save(f"{tmp}/tokenizer.json")
        shutil.copy(TEMPLATE, f"{tmp}/chat_template.jinja")
        nano, chat = load_tokenizer(tmp), load_chat_format(tmp)
    print(f"vocabulary: {len(ranks):,} tokens")

    files = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, text=True,
                           check=True).stdout.split("\0")
    n_files = n_tokens = wrong = 0
    for name in filter(None, files):
        try:
            text = (ROOT / name).read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue  # images, fonts, weights
        ids = hf.encode(text, add_special_tokens=False).ids
        n_files, n_tokens = n_files + 1, n_tokens + len(ids)
        wrong += nano.encode(text) != ids or nano.decode(ids) != hf.decode(ids)
    print(f"repo text: {n_files} files, {n_tokens:,} tokens, {wrong} files differ")

    # Unicode 3.2 characters only: HF's bundled NFC tables predate Unicode 10's combining marks
    old = unicodedata.ucd_3_2_0
    chars = [chr(c) for c in range(0x110000) if old.category(chr(c)) not in ("Cn", "Co", "Cs")]
    common = [*" \n\r\t'sStTlLdD01aé中\u0301\u00a0", "<|im_end|>", " the", "tion"]
    rng = random.Random(args.seed)
    bad_text = bad_ids = 0
    for _ in range(args.fuzz):
        text = "".join(rng.choice(rng.choice((chars, common))) for _ in range(rng.randint(1, 20)))
        bad_text += nano.encode(text) != hf.encode(text, add_special_tokens=False).ids
        ids = [rng.randrange(151_936) for _ in range(10)]  # the model's padded output size
        stream = StreamDecoder(nano)
        streamed = "".join([stream.push(i) for i in ids] + [stream.finish()])
        bad_ids += not streamed == nano.decode(ids) == hf.decode(ids)
    print(f"random text: {args.fuzz:,} strings, {bad_text} differ")
    print(f"random ids, decoded whole and streamed: {args.fuzz:,} sequences, {bad_ids} differ")

    common.remove("<|im_end|>")  # in a message this is text here but ends the turn in HF
    bad_chat = 0
    for _ in range(args.chats):
        messages = [{"role": rng.choice(ROLES), "content": "".join(
            rng.choice(rng.choice((chars, common))) for _ in range(rng.randint(0, 20)))}
            for _ in range(rng.randint(1, 6))]
        ids = hf_chat.apply_chat_template(messages, add_generation_prompt=True, return_dict=False)
        bad_chat += chat.encode(nano, messages) != ids
    print(f"random conversations: {args.chats:,}, {bad_chat} differ")
    raise SystemExit(bool(wrong or bad_text or bad_ids or bad_chat))


if __name__ == "__main__":
    main()
