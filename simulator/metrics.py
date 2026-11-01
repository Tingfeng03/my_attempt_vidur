"""Calculate request and workload metrics from completed simulations."""

import math
from dataclasses import dataclass

from .models import Request, RequestPhase


@dataclass
class RequestMetrics:
    request_id: int
    time_to_first_token: float  # seconds
    latency: float  # seconds


@dataclass
class WorkloadMetrics:
    request_metrics: list[RequestMetrics]
    request_count: int
    output_token_count: int
    observation_interval_seconds: float | None
    request_throughput_per_second: float | None
    output_token_throughput_per_second: float | None


def calculate_metrics(completed_requests: list[Request]) -> WorkloadMetrics:
    """Calculate metrics after a successful run, using all completed requests.

    Empty workloads have no observation interval. A zero-length interval has
    no defined throughput. Neither case is reported as a zero throughput.
    """
    request_metrics = []
    for request in completed_requests:
        first_token_at = request.first_token_at
        completed_at = request.completed_at

        if (request.phase != RequestPhase.COMPLETE
                or request.decode_generated != request.output_tokens
                or first_token_at is None or completed_at is None):
            raise ValueError(f"Request {request.request_id} is incomplete")
        
        if (not all(math.isfinite(t) for t in (request.arrived_at, first_token_at, completed_at))
                or not 0 <= request.arrived_at <= first_token_at <= completed_at):
            raise ValueError(f"Request {request.request_id} has invalid timestamps")

        request_metrics.append(RequestMetrics(
            request_id=request.request_id,
            time_to_first_token=first_token_at - request.arrived_at,
            latency=completed_at - request.arrived_at,
        ))

    count = len(completed_requests)
    output_count = sum(request.decode_generated for request in completed_requests)
    interval = None
    
    if completed_requests:
        interval = (max(request.completed_at for request in completed_requests)
                    - min(request.arrived_at for request in completed_requests))

    return WorkloadMetrics(
        request_metrics=request_metrics,
        request_count=count,
        output_token_count=output_count,
        observation_interval_seconds=interval,
        request_throughput_per_second=count / interval if interval else None,
        output_token_throughput_per_second=output_count / interval if interval else None,
    )
