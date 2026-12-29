"""Data shared by the simulator components."""

from dataclasses import dataclass, field
from enum import Enum, auto


class RequestPhase(Enum):
    WAITING = auto()
    PREFILL = auto()
    DECODE = auto()
    COMPLETE = auto()

class V1RequestPhase(Enum):
    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()
    PREEMPTED = auto()

@dataclass
class Request:
    request_id: int
    arrived_at: float
    prompt_tokens: int
    output_tokens: int
    phase: RequestPhase = RequestPhase.WAITING
    prefill_processed: int = 0
    decode_generated: int = 0
    completed_at: float | None = None
    input_order: int = -1
    first_token_at: float | None = None

@dataclass
class V1Request:
    request_id: int
    arrived_at: float
    prompt_tokens: int
    output_tokens: int
    num_computed_tokens: int = 0
    num_output_tokens: int = 0
    status: V1RequestPhase = V1RequestPhase.WAITING
    first_token_at: float | None = None
    completed_at: float | None = None
    prompt_token_ids: tuple[int, ...] | None = None
    output_token_ids: list[int] = field(default_factory=list)

    @property
    def num_new_tokens(self) -> int:
        return self.prompt_tokens + self.num_output_tokens - self.num_computed_tokens

    def __post_init__(self):
        if self.prompt_token_ids is not None and len(self.prompt_token_ids) != self.prompt_tokens:
            raise ValueError("Number of prompt token id must equal to prompt token")
        

@dataclass
class Batch:
    requests: list[Request]
    num_tokens: list[int]  # One token count per request, in matching order.


@dataclass
class V1Batch:
    requests: list[V1Request]
    num_tokens: list[int]
    # Counts at dispatch, in request order, before the scheduler advances progress.
    computed_before: tuple[int, ...]
    output_before: tuple[int, ...]


@dataclass(frozen=True)
class SchedulingDecision:
    """One scheduler call, including evictions when no batch can run."""

    batch: Batch | V1Batch | None = None
    preempted: tuple[Request, ...] = ()


@dataclass(frozen=True)
class BatchRecord:
    """Immutable snapshot of one scheduled batch, in simulated seconds."""

    start_time: float
    end_time: float
    request_ids: tuple[int, ...]
    scheduled_tokens: tuple[int, ...]


class EventType(Enum):
    ARRIVAL = auto()
    BATCH_END = auto()


@dataclass
class Event:
    time: float
    kind: EventType
    request: Request | V1Request | None = None
    batch: Batch | V1Batch | None = None
