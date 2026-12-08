from dataclasses import dataclass, field
from enum import Enum, auto
from itertools import count
from typing import List

c = count()

class Status(Enum):
    NOT_STARTED = auto()
    WAITING = auto()
    RUNNING = auto()
    COMPLETED = auto()


@dataclass
class Request:
    prompt: str
    max_new_tokens: int = 1024
    eos_token_ids: tuple[int, ...] = (151645, 151643)
    request_id: int = field(default_factory=c.__next__)

    # Filled by the scheduler
    prompt_token_ids: List[int] = field(default_factory=list)
    output_token_ids: List[int] = field(default_factory=list)
    output_text: str = ""
    status: Status = Status.NOT_STARTED
    finish_reason: str | None = None
    slot: int | None = None

    @property
    def last_token_id(self) -> int:
        return self.output_token_ids[-1]

    @property
    def num_tokens(self) -> int:
        return len(self.prompt_token_ids) + len(self.output_token_ids)


@dataclass
class Chunk:
    request_id: int
    chunk: str          # decoded text
    chunk_token: int    # token id
    finished: bool = False
    finish_reason: str | None = None

