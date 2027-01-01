"""Validate that the timing and diagnostic passes measured the same calls."""

from math import isfinite
from statistics import median


def replay_arrivals(workload, records):
    arrivals = [request_id for record in records for request_id in record["arrivals"]]
    if arrivals != [str(row["request_id"]) for row in workload]:
        raise ValueError("Recorded arrival IDs must match the workload order")
    return {step: len(record["arrivals"]) for step, record in enumerate(records, 1)}


def validate_passes(timing, diagnostic):
    if len(timing) != len(diagnostic):
        raise ValueError(f"Different call counts: timing={len(timing)}, diagnostic={len(diagnostic)}")
    for step, (timed, traced) in enumerate(zip(timing, diagnostic), 1):
        if timed["step"] != step or traced["step"] != step:
            raise ValueError(f"Call {step}: invalid step index")
        for field in ("arrivals", "selected", "emitted", "emitted_token_ids", "completed"):
            if timed[field] != traced[field]:
                raise ValueError(f"Call {step}: different {field}")


def join_measurements(timing, diagnostic, forward_seconds):
    validate_passes(timing, diagnostic)
    expected = {record["step"] for record in diagnostic if record["selected"]}
    if forward_seconds.keys() != expected:
        missing = sorted(expected - forward_seconds.keys())
        extra = sorted(forward_seconds.keys() - expected)
        raise ValueError(f"Forward measurements mismatch: missing calls {missing}, extra calls {extra}")
    joined = []
    for timed, traced in zip(timing, diagnostic):
        active = timed["step_wall_seconds"]
        forward = forward_seconds.get(timed["step"])
        if not isfinite(active) or active <= 0:
            raise ValueError(f"Call {timed['step']}: invalid engine step duration {active}")
        if traced["selected"] and (forward is None or not isfinite(forward) or forward <= 0):
            raise ValueError(f"Call {timed['step']}: invalid forward duration {forward}")
        joined.append(dict(traced, enqueue_offsets_seconds=timed["enqueue_offsets_seconds"],
                           step_wall_seconds=active, forward_seconds=forward,
                           active_step_seconds=active if forward is not None else None,
                           outside_forward_seconds=active - forward if forward is not None else None))
    return joined


def validate_completions(workload, records):
    completed = {}
    for record in records:
        for request_id, count in record["completed"].items():
            if request_id in completed:
                raise ValueError(f"Call {record['step']}: duplicate completion for {request_id}")
            completed[request_id] = count
    if completed != {str(row["request_id"]): row["output_tokens"] for row in workload}:
        raise ValueError("Completion IDs or output counts differ from the workload")
    return len(completed)


def summarize_overhead(pairs):
    if len(pairs) != 3:
        raise ValueError("The overhead check requires three on/off pairs")
    ratios = []
    for pair in pairs:
        on, off = pair["on_seconds"], pair["off_seconds"]
        if not all(isfinite(value) and value > 0 for value in (on, off)):
            raise ValueError("Whole-workload durations must be positive and finite")
        ratios.append(on / off)
    slowdown = median(ratios) - 1
    return dict(pairs=pairs, ratios=ratios, median_slowdown=slowdown,
                limit=0.02, passed=median(ratios) <= 1.02)
