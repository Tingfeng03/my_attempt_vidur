"""Data shared by the simulator components."""

from dataclasses import dataclass
from enum import Enum, auto


class RequestPhase(Enum):
    WAITING = auto()
    PREFILL = auto()
    DECODE = auto()
    COMPLETE = auto()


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
class Batch:
    requests: list[Request]
    num_tokens: list[int]  # One token count per request, in matching order.


@dataclass(frozen=True)
class SchedulingDecision:
    """One scheduler call, including evictions when no batch can run."""

    batch: Batch | None = None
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
    request: Request | None = None
    batch: Batch | None = None
