from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any

_ids = itertools.count()


class Status(Enum):
    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()


@dataclass
class Sequence:
    prompt: list[int]
    max_new_tokens: int
    stop_tokens: frozenset[int] = frozenset()  # any of these ends the sequence; kept in `output`
    id: int = field(default_factory=lambda: next(_ids))
    output: list[int] = field(default_factory=list)
    status: Status = Status.WAITING
    finish_reason: str | None = None  # "stop" (sampled a stop token) or "length"
    # per-request SamplingParams (None = the runner's own settings) and, for a seeded request,
    # the torch.Generator only its tokens consume
    sampling: Any = None
    gen: Any = field(default=None, repr=False)

    @property
    def num_tokens(self) -> int:
        return len(self.prompt) + len(self.output)

    @property
    def tokens(self) -> list[int]:
        return self.prompt + self.output

    def append(self, token: int) -> None:
        self.output.append(token)
        # checked in this order so a stop token in the very last slot still counts as "stop"
        if token in self.stop_tokens:
            self.finish_reason = "stop"
        elif len(self.output) >= self.max_new_tokens:
            self.finish_reason = "length"
        if self.finish_reason:
            self.status = Status.FINISHED

    @property
    def done(self) -> bool:
        return self.status is Status.FINISHED
