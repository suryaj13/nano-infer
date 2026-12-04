from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from enum import Enum, auto

_ids = itertools.count()


class Status(Enum):
    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()


@dataclass
class Sequence:
    prompt: list[int]
    max_new_tokens: int
    eos_token: int | None = None
    id: int = field(default_factory=lambda: next(_ids))
    output: list[int] = field(default_factory=list)
    status: Status = Status.WAITING

    @property
    def num_tokens(self) -> int:
        return len(self.prompt) + len(self.output)

    @property
    def tokens(self) -> list[int]:
        return self.prompt + self.output

    def append(self, token: int) -> None:
        self.output.append(token)
        if len(self.output) >= self.max_new_tokens or token == self.eos_token:
            self.status = Status.FINISHED

    @property
    def done(self) -> bool:
        return self.status is Status.FINISHED
