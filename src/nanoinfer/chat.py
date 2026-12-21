"""Chat messages in, prompt tokens out, in the ChatML layout Qwen2 / Qwen2.5 are trained on:

    <|im_start|>user\\nWhat is a KV cache?<|im_end|>\\n<|im_start|>assistant\\n

The usual way is to render the checkpoint's Jinja template to one string and tokenize that. Once
the text is flat, a <|im_end|> the user typed looks the same as one the template wrote, so a
message can close its own turn and open a system one. Here the control tokens are placed by id and
message text is always encoded as text, so only `ChatFormat` can start or end a turn. For messages
that don't contain control tokens the ids are the same as Hugging Face's.

The layout is written out by hand, so `load_chat_format` renders the checkpoint's own template on
a few probe conversations and refuses a checkpoint that lays them out differently.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .tokenizer import Tokenizer

START, END = "<|im_start|>", "<|im_end|>"
ROLES = ("system", "user", "assistant")

# Whitespace, empty text, reasoning tags and a late system message: the places where chat
# templates tend to trim, drop or move something.
_PROBES = [
    [("user", "hi")],
    [("system", "Be brief."), ("user", "hi")],
    [("system", ""), ("user", "")],
    [("user", " a \n"), ("assistant", "\n b "), ("user", "\n\nc")],
    [("user", "a"), ("assistant", "<think>\nb\n</think>\n\nc"), ("user", "d"), ("assistant", "e")],
    [("system", " s "), ("user", "a"), ("system", "t"), ("assistant", "b"), ("user", "c")],
]


@dataclass(frozen=True)
class ChatFormat:
    """`default_system` is the system message the template adds when a conversation doesn't start
    with one (Qwen2.5 has one), or None if it adds nothing."""

    default_system: str | None = None

    def turns(self, messages: list[dict]) -> list[tuple[str, str]]:
        """Validated (role, content) pairs, with the default system message in place.

        Qwen's template skips a message whose role it doesn't know. That would lose part of the
        conversation without a word, so here it raises, as do tool calls (not supported yet).
        """
        if not messages:
            raise ValueError("no messages")
        out = []
        for i, m in enumerate(messages):
            if m.get("role") not in ROLES:
                raise ValueError(f"message {i}: unsupported role {m.get('role')!r}")
            if not isinstance(m.get("content"), str):
                raise TypeError(f"message {i}: content must be a string")
            if m.get("tool_calls"):
                raise ValueError(f"message {i}: tool calls are not supported")
            out.append((m["role"], m["content"]))
        if out[0][0] != "system" and self.default_system is not None:
            out.insert(0, ("system", self.default_system))
        return out

    def render(self, messages: list[dict], add_generation_prompt: bool = True) -> str:
        """The prompt as text, for reading and for comparing with a template. To run the model use
        `encode`: tokenizing this string would let message text act as control tokens."""
        text = "".join(f"{START}{role}\n{content}{END}\n" for role, content in self.turns(messages))
        return text + f"{START}assistant\n" if add_generation_prompt else text

    def encode(self, tokenizer: Tokenizer, messages: list[dict],
               add_generation_prompt: bool = True) -> list[int]:
        """Prompt token ids. `add_generation_prompt` opens the assistant's turn, so the model
        answers instead of continuing the user's message."""
        start, end = (_control_id(tokenizer, t) for t in (START, END))
        newline = tokenizer.encode("\n")
        ids: list[int] = []
        for role, content in self.turns(messages):
            # one call for role and content: BPE may merge the newline between them with
            # whitespace at the start of the message
            text = tokenizer.encode(f"{role}\n{content}", allow_special=False)
            ids += [start, *text, end, *newline]
        if add_generation_prompt:
            ids += [start, *tokenizer.encode("assistant\n")]
        return ids


def _control_id(tokenizer: Tokenizer, token: str) -> int:
    ids = tokenizer.encode(token)
    if len(ids) != 1 or ids[0] not in tokenizer.special_ids:
        raise ValueError(f"the tokenizer has no control token {token}")
    return ids[0]


def load_chat_format(path: str | Path) -> ChatFormat:
    """Read the chat template of a local HF checkpoint directory.

    Takes the default system message from the template and checks that `ChatFormat` lays out every
    probe conversation exactly as the template does; raises ValueError if not. The probes can't
    prove two templates equal, but they catch the ways ChatML variants usually differ.
    """
    from jinja2 import TemplateError  # optional dep: pip install -e ".[hf]"

    template, variables = _read_template(Path(path))
    try:
        render = _compile(template, variables)
        # whatever comes before the only turn of this conversation is the default system message
        head, tail = f"{START}system\n", f"{END}\n{START}user\nhi{END}\n"
        text = render([{"role": "user", "content": "hi"}], False)
        default = None
        if text.startswith(head) and text.endswith(tail):
            default = text[len(head):-len(tail)]
        chat = ChatFormat(default)
        for probe in _PROBES:
            messages = [{"role": role, "content": content} for role, content in probe]
            for generation in (False, True):
                want, got = render(messages, generation), chat.render(messages, generation)
                if want != got:
                    raise ValueError(f"unsupported chat template: it renders {want!r}, "
                                     f"plain ChatML is {got!r}")
    except TemplateError as e:
        raise ValueError(f"unsupported chat template: {e}") from e
    return chat


def _read_template(path: Path) -> tuple[str, dict[str, str]]:
    """The Jinja source, and the special tokens (bos_token, ...) it may refer to by name."""
    file = path / "tokenizer_config.json"
    config = json.loads(file.read_text(encoding="utf-8")) if file.exists() else {}
    template = config.get("chat_template")
    if isinstance(template, list):  # several named templates, e.g. one just for tool use
        template = {t["name"]: t["template"] for t in template}.get("default")
    own_file = path / "chat_template.jinja"  # where transformers 5 saves it; wins over the config
    if own_file.exists():
        template = own_file.read_text(encoding="utf-8")
    if not template:
        raise ValueError(f"no chat template in {path}: is this a base model?")
    tokens = {k: v["content"] if isinstance(v, dict) else v
              for k, v in config.items() if k.endswith("_token") and isinstance(v, (str, dict))}
    return template, tokens


def _compile(template: str, variables: dict[str, str]):
    """render(messages, add_generation_prompt), with the Jinja settings Hugging Face uses. The
    template is code that came with a download, hence the sandbox."""
    from jinja2.exceptions import TemplateError
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def raise_exception(message):
        raise TemplateError(message)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                        extensions=["jinja2.ext.loopcontrols"])
    env.globals["raise_exception"] = raise_exception
    compiled = env.from_string(template)
    return lambda messages, generation: compiled.render(
        messages=messages, add_generation_prompt=generation, tools=None, documents=None,
        **variables)
