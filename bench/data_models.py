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
class RequestMetrics:
    t_send: float = field(default=0.0)  # When request send to process
    t_process: float = field(default=0.0) # When request start processing
    t_1: float = field(default=0.0)  # When first token come after prefill phase
    t_n: float = field(default=0.0)  # when last token out in decode phase
    t_end: float = field(default=0.0)  # When Request End of process

    n_out: int = field(default=0)  # total number of token generated
    t_i: list[float] = field(default_factory=list)  # each token timestamp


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

    metrics: RequestMetrics = field(default_factory=RequestMetrics)

    @property
    def last_token_id(self) -> int:
        return self.output_token_ids[-1]

    @property
    def num_tokens(self) -> int:
        return len(self.prompt_token_ids) + len(self.output_token_ids)


@dataclass
class Chunk:
    request_id: int
    chunk: str  # decoded text
    chunk_token: int  # token id
    finished: bool = False
    finish_reason: str | None = None
