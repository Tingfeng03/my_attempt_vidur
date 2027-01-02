"""Validate persisted Phase 10 timing evidence against the frozen workload."""

import json
from math import isfinite
from statistics import median

from fixtures_v1 import digest
from timing_validation import replay_arrivals, validate_completions


def positive_duration(value):
    return type(value) in (int, float) and isfinite(value) and value > 0


def validate_capture(dataset, case, manifest, records):
    """Check the evidence before accepting a new or resumed run."""
    workload, options = case["workload"], case["options"]
    if manifest["dataset"] != dataset or manifest["scenario"] != case["name"]:
        raise ValueError("Capture split or case does not match the frozen experiment")
    if (any(manifest.get(key) != case.get(key) for key in ("family", "pair", "side"))
            or manifest.get("seed") != options.get("seed")
            or manifest.get("worker_warmup_repetitions", 0) != case.get("worker_warmup_repetitions", 0)):
        raise ValueError("Capture labels, seed, or warm-up differ from the frozen experiment")
    if (digest(manifest["workload"]) != digest(workload)
            or manifest["fixture"] != json.loads(json.dumps(options))
            or manifest["workload_sha256"] != digest([workload, options.get("arrivals")])):
        raise ValueError("Capture workload, fixture, or digest differs from the frozen experiment")
    if not records or manifest["total_calls"] != len(records):
        raise ValueError("Capture is missing engine calls")
    if not positive_duration(manifest["timing_workload_seconds"]):
        raise ValueError("Capture has an invalid whole-workload duration")

    arrivals = replay_arrivals(workload, records)
    fixed_intake = options.get("arrivals")
    if fixed_intake is not None and list(arrivals.values()) != (
        fixed_intake + [0] * (len(records) - len(fixed_intake))
    ):
        raise ValueError("Capture intake differs from the frozen call schedule")

    batchless = []
    emitted = {}
    for call, row in enumerate(records, 1):
        if row["step"] != call:
            raise ValueError(f"Capture calls are out of sequence at call {call}")
        wall = row["step_wall_seconds"]
        active = row["active_step_seconds"]
        forward = row["forward_seconds"]
        outside = row["outside_forward_seconds"]
        if not positive_duration(wall):
            raise ValueError(f"Invalid wall duration at call {call}")
        if row["selected"]:
            if not positive_duration(active) or not positive_duration(forward) or wall != active:
                raise ValueError(f"Invalid measured duration at call {call}")
            if outside != active - forward:
                raise ValueError(f"Invalid time outside forward at call {call}")
        else:
            batchless.append(call)
            if any(value is not None for value in (active, forward, outside)):
                raise ValueError(f"Unexpected batch timing at batchless call {call}")
        for request, count in row["emitted"].items():
            if count != 1:
                raise ValueError(f"Invalid token emission at call {call} for {request}")
            emitted[request] = emitted.get(request, 0) + count
        if any(emitted.get(request) != count for request, count in row["completed"].items()):
            raise ValueError(f"Emissions and completion disagree at call {call}")
    if batchless != manifest["batchless_calls"]:
        raise ValueError("Capture batchless call index does not match its records")
    if (validate_completions(workload, records) != manifest["completed_requests"]
            or emitted != {str(row["request_id"]): row["output_tokens"] for row in workload}):
        raise ValueError("Capture completion or emission totals do not match the workload")

    capacity = manifest["effective"]["usable_kv_blocks"]
    drained = dict(free_blocks=capacity, drained=True)
    cold = dict(drained, cached_blocks=0)
    if (type(capacity) is not int or capacity < 1 or
            (options["capacity"] is not None and capacity != options["capacity"]) or
            manifest["initial"] != cold or manifest["diagnostic_start"] != cold or
            manifest["timing_drain"] != drained or manifest["diagnostic_drain"] != drained):
        raise ValueError("Capture cache capacity, reset, or drain differs from the expected state")
    for boundary, state in (("initial", manifest["diagnostic_initial"]),
                            ("final", records[-1]["after_step"])):
        if state["free_blocks"] != capacity or any(state[key] for key in ("running", "waiting", "requests")):
            raise ValueError(f"Capture diagnostic {boundary} state has a nonempty queue or KV cache")


def compare_pair_timings(pair_timings):
    """Report repeatability against the proposed Phase 10.5 rule."""
    report = {}
    for pair, sides in sorted(pair_timings.items()):
        base, variant = sides["base"], sides["variant"]
        change = (median(variant) - median(base)) / median(base)
        disjoint = max(base) < min(variant) or max(variant) < min(base)
        report[pair] = dict(
            base_seconds=dict(count=len(base), minimum=min(base), median=median(base), maximum=max(base)),
            variant_seconds=dict(count=len(variant), minimum=min(variant),
                                 median=median(variant), maximum=max(variant)),
            median_relative_change=change, ranges_disjoint=disjoint,
            informative=disjoint and abs(change) >= 0.05,
        )
    return report
