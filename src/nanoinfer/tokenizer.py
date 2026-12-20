"""Byte-level BPE, the tokenizer Qwen2 / Qwen2.5 use: text in, token ids out, and back.

Encoding runs in four steps:

1. cut the text at control tokens such as <|im_end|>, which map straight to one id
2. normalize the rest (NFC) and split it into word-like pieces with the checkpoint's regex;
   merges never cross a piece boundary
3. turn each piece into its UTF-8 bytes, one symbol per byte, so no input is ever unknown
4. repeatedly join the adjacent pair with the lowest merge rank until none is left

`load_tokenizer` reads tokenizer.json from a local checkpoint directory; it never downloads.
Ids match Hugging Face's, except next to combining marks added since Unicode 10: NFC here uses
Python's Unicode tables, and the `tokenizers` library bundles older ones that leave those alone.
`StreamDecoder` turns tokens into text as they are generated.
"""

from __future__ import annotations

import codecs
import heapq
import json
import unicodedata
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path

import regex  # unlike `re`, it has \p{L} and \p{N}


def _byte_symbols() -> dict[int, str]:
    """GPT-2's printable stand-in for each byte, which is how the vocab file spells tokens.

    Bytes that already print stand for themselves; the other 68 (space, control characters, ...)
    become U+0100 onwards, e.g. a space is 'Ġ'.
    """
    table = {b: chr(b) for b in (*range(0x21, 0x7F), *range(0xA1, 0xAD), *range(0xAE, 0x100))}
    for b in range(256):
        if b not in table:
            table[b] = chr(0x100 + len(table) - 188)
    return table


BYTE_TO_SYMBOL = _byte_symbols()
SYMBOL_TO_BYTE = {s: b for b, s in BYTE_TO_SYMBOL.items()}


class Tokenizer:
    """`vocab` and `merges` as in tokenizer.json; `added` maps added tokens to ids, and the ones
    also in `special` are control tokens: hidden by `decode` unless asked for."""

    def __init__(self, vocab: dict[str, int], merges: list[tuple[str, str]], pattern: str,
                 added: dict[str, int] | None = None, special: Iterable[str] = (),
                 nfc: bool = True):
        added = added or {}
        missing = [b for b, s in BYTE_TO_SYMBOL.items() if s not in vocab]
        if missing:
            raise ValueError(f"not a byte-level vocab: no token for {len(missing)} of 256 bytes")
        self._byte_ids = [vocab[BYTE_TO_SYMBOL[b]] for b in range(256)]
        # (left id, right id) -> (rank, merged id); a lower rank was learned earlier, so wins
        self._merges = {(vocab[a], vocab[b]): (rank, vocab[a + b])
                        for rank, (a, b) in enumerate(merges)}
        self._pattern = regex.compile(pattern)
        self._nfc = nfc
        self._added = dict(added)
        self.special_ids = frozenset(added[t] for t in special)
        self._split_all = self._splitter(added)
        self._split_plain = self._splitter(t for t in added if added[t] not in self.special_ids)
        self._bytes = {i: bytes(SYMBOL_TO_BYTE[c] for c in t) for t, i in vocab.items()
                       if t not in added}
        self._bytes |= {i: t.encode() for t, i in added.items()}
        self._bpe = lru_cache(maxsize=65536)(self._merge)  # words repeat, so most calls hit

    @staticmethod
    def _splitter(tokens: Iterable[str]) -> regex.Pattern | None:
        # longest first: a token may be a prefix of another one
        tokens = sorted(tokens, key=len, reverse=True)
        return regex.compile("(" + "|".join(map(regex.escape, tokens)) + ")") if tokens else None

    def encode(self, text: str, allow_special: bool = True) -> list[int]:
        """Token ids of `text`.

        Pass `allow_special=False` for text you don't control: a user who types <|im_end|> then
        gets those characters tokenized as ordinary text instead of ending their own turn.
        """
        split = self._split_all if allow_special else self._split_plain
        ids: list[int] = []
        # splitting on a capture group puts the added tokens at the odd positions
        for n, part in enumerate(split.split(text) if split else [text]):
            if n % 2:
                ids.append(self._added[part])
                continue
            if self._nfc:
                part = unicodedata.normalize("NFC", part)
            end = 0
            for m in self._pattern.finditer(part):
                if m.start() > end:  # text the pattern skips is still a piece
                    ids += self._bpe(part[end:m.start()])
                ids += self._bpe(m.group())
                end = m.end()
            if end < len(part):
                ids += self._bpe(part[end:])
        return ids

    def _merge(self, piece: str) -> tuple[int, ...]:
        """BPE over one piece.

        Symbols sit in a linked list and candidate pairs in a heap, so a piece of n bytes takes
        O(n log n). Rescanning for the best pair after each merge is O(n^2), which matters because
        the pattern makes one piece out of any run of letters, e.g. a whole Chinese clause.
        """
        ids: list[int | None] = [self._byte_ids[b] for b in piece.encode()]
        n = len(ids)
        prev, next_ = list(range(-1, n - 1)), list(range(1, n + 1))
        heap: list[tuple[int, int, int, int]] = []

        def push(i: int, j: int) -> None:
            if i >= 0 and j < n and (found := self._merges.get((ids[i], ids[j]))):
                heapq.heappush(heap, (found[0], i, ids[i], ids[j]))

        for i in range(n - 1):
            push(i, i + 1)
        while heap:
            _, i, left, right = heapq.heappop(heap)
            j = next_[i]
            if j >= n or ids[i] != left or ids[j] != right:
                continue  # an earlier merge already consumed one side of this pair
            ids[i], ids[j] = self._merges[left, right][1], None
            next_[i] = next_[j]
            if next_[j] < n:
                prev[next_[j]] = i
            push(prev[i], i)
            push(i, next_[i])
        return tuple(t for t in ids if t is not None)

    def token_bytes(self, token: int, skip_special: bool = True) -> bytes:
        """The bytes one token stands for: possibly only part of a character.

        Ids with no token give nothing, as in Hugging Face. They can be sampled, because Qwen pads
        its embedding table past the end of the vocabulary.
        """
        if skip_special and token in self.special_ids:
            return b""
        return self._bytes.get(token, b"")

    def decode(self, ids: Iterable[int], skip_special: bool = True) -> str:
        return b"".join(self.token_bytes(i, skip_special) for i in ids).decode(errors="replace")


class StreamDecoder:
    """Text of one request, token by token.

    A character can span several tokens, so decoding each token alone would show '\\ufffd' halves.
    This holds back an unfinished character until its last byte arrives. The pieces, plus
    `finish()`, always join up to exactly `Tokenizer.decode` of the whole output.
    """

    def __init__(self, tokenizer: Tokenizer, skip_special: bool = True):
        self._tokenizer, self._skip_special = tokenizer, skip_special
        self._utf8 = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def push(self, token: int) -> str:
        """Text that became complete with this token; often '' in the middle of an emoji."""
        return self._utf8.decode(self._tokenizer.token_bytes(token, self._skip_special))

    def finish(self) -> str:
        """Flush: a character cut off by the length limit comes out as '\\ufffd'."""
        return self._utf8.decode(b"", final=True)


def load_tokenizer(path: str | Path) -> Tokenizer:
    """Read tokenizer.json from a local HF checkpoint directory, refusing any setting that this
    tokenizer would silently get wrong."""
    d = json.loads((Path(path) / "tokenizer.json").read_text(encoding="utf-8"))
    model = d["model"]
    if model.get("type") != "BPE":
        raise ValueError(f"expected a BPE tokenizer, got {model.get('type')!r}")
    for key in ("dropout", "unk_token", "continuing_subword_prefix", "end_of_word_suffix",
                "byte_fallback", "ignore_merges"):
        if model.get(key):
            raise ValueError(f"unsupported BPE option {key}={model[key]!r}")
    normalizer = d.get("normalizer")
    if normalizer not in (None, {"type": "NFC"}):
        raise ValueError(f"unsupported normalizer {normalizer}")
    post = d.get("post_processor") or {"type": "ByteLevel"}
    # transformers 5 writes a template even when it adds no tokens, which is fine to skip
    if post["type"] != "ByteLevel" and (post["type"] != "TemplateProcessing"
                                        or post["special_tokens"]):
        raise ValueError(f"unsupported post_processor {post['type']!r}")
    if (d.get("decoder") or {}).get("type") != "ByteLevel":
        raise ValueError("expected a ByteLevel decoder")
    added = d.get("added_tokens", [])
    for t in added:
        if any(t.get(flag) for flag in ("single_word", "lstrip", "rstrip", "normalized")):
            raise ValueError(f"unsupported matching flags on added token {t['content']!r}")
    # newer files store a merge as ["a", "b"], older ones as "a b"
    merges = [tuple(m.split(" ")) if isinstance(m, str) else tuple(m) for m in model["merges"]]
    return Tokenizer(model["vocab"], merges, _split_pattern(d.get("pre_tokenizer")),
                     added={t["content"]: t["id"] for t in added},
                     special=[t["content"] for t in added if t["special"]],
                     nfc=normalizer is not None)


def _split_pattern(pre: dict | None) -> str:
    """The regex of a [Split(regex), ByteLevel] pre-tokenizer, the layout Qwen2 files have."""
    match pre:
        case {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": pattern}, "behavior": "Isolated",
             "invert": False},
            {"type": "ByteLevel", "add_prefix_space": False, "use_regex": False},
        ]}:
            return pattern
    raise ValueError(f"unsupported pre_tokenizer {pre}")
