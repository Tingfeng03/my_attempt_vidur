"""Freeze Phase 04 calibration on development data or score a held-out series."""

import argparse
from functools import lru_cache
from hashlib import sha256
import json
import math
from pathlib import Path
import platform
from statistics import median, quantiles
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "harness/phase-03-helper")]
from verify_phase_03 import (
    CsvWorkload, EventQueue, ObservedKVCache, PROFILES, RandomForestPredictor,
    RequestPhase, Simulator, VLLMReplicaScheduler, replay_capture, verify_drain,
)

LIMITS = {f"{metric}_{stat}": limit for metric in ("ttft", "gap", "latency")
          for stat, limit in (("median", 0.20), ("p95", 0.30))}
LIMITS["output_tokens_per_second"] = 0.10


def emissions(steps, expected):
    counts = dict.fromkeys(expected, 0)
    emitted = {request_id: [] for request_id in expected}
    completed = {}
    previous = 0.0
    for _, started, finished, outputs in steps:
        if not all(map(math.isfinite, (started, finished))) or not previous <= started < finished:
            raise ValueError("Invalid step timestamps")
        previous = finished
        seen = set()
        for request_id, cumulative, terminal in outputs:
            if request_id not in expected or request_id in seen or request_id in completed:
                raise ValueError(f"Unexpected output for request {request_id}")
            seen.add(request_id)
            delta = cumulative - counts[request_id]
            if delta not in (0, 1) or cumulative > expected[request_id]:
                raise ValueError(f"Invalid cumulative count for request {request_id}: {cumulative}")
            counts[request_id] = cumulative
            if delta == 1:
                emitted[request_id].append(finished)
            if terminal:
                if cumulative != expected[request_id]:
                    raise ValueError(f"Wrong completion count for request {request_id}")
                completed[request_id] = finished
    if completed.keys() != expected.keys():
        raise ValueError("Timed workload did not complete every request exactly once")
    return emitted, completed


def p95(values):
    return quantiles(values, n=20, method="inclusive")[-1] if len(values) > 1 else values[0]


def summarize(arrivals, emitted, completed):
    ttft, gaps, latencies = [], [], []
    for request_id, arrival in arrivals.items():
        times = emitted[request_id]
        completion = completed[request_id]
        if not times or not arrival <= times[0] <= times[-1] <= completion:
            raise ValueError(f"Invalid token or completion timestamps for {request_id}")
        ttft.append(times[0] - arrival)
        gaps.extend(right - left for left, right in zip(times, times[1:]))
        latencies.append(completion - arrival)
    interval = max(completed.values()) - min(arrivals.values())
    metrics = {}
    for name, values in (("ttft", ttft), ("gap", gaps), ("latency", latencies)):
        metrics[f"{name}_median"] = median(values)
        metrics[f"{name}_p95"] = p95(values)
    metrics["output_tokens_per_second"] = sum(map(len, emitted.values())) / interval
    return metrics


def relative_errors(reference, estimate):
    return {metric: estimate[metric] / reference[metric] - 1 for metric in LIMITS}


def worst_normalized_error(errors):
    return max(abs(errors[metric]) / limit for metric, limit in LIMITS.items())


def passes_timing(errors):
    worst = worst_normalized_error(errors)
    return worst <= 1 or math.isclose(worst, 1, rel_tol=1e-12)


class CachedPredictor(RandomForestPredictor):
    """Reuse deterministic operation estimates across the local replays."""

    def _predict(self, name, features):
        return self._predict_features(name, tuple(features.items()))

    @lru_cache(maxsize=4096)
    def _predict_features(self, name, features):
        return super()._predict(name, dict(features))


class BatchPredictor:
    def __init__(self, base, scales):
        self.base = base
        self.scales = scales
        self.estimates = []

    def estimate_seconds(self, batch):
        kind = "prefill" if any(
            request.phase is RequestPhase.PREFILL for request in batch.requests
        ) else "decode"
        raw = self.base.estimate_seconds(batch)
        self.estimates.append((kind, raw))
        return raw * self.scales[kind]


class TimedSimulator(Simulator):
    def __init__(self, *args):
        super().__init__(*args)
        self.emitted = {}
        self.decisions = []
        self.arrivals_since_schedule = []

    def on_arrival(self, request):
        super().on_arrival(request)
        self.arrivals_since_schedule.append(str(request.request_id))

    def schedule_next_batch(self):
        pending = bool(self.waiting)
        decision = super().schedule_next_batch()
        if not pending:
            return decision
        batch = decision.batch
        self.decisions.append({
            "arrivals": self.arrivals_since_schedule,
            "selected": [] if batch is None else [
                {"request_id": str(request.request_id), "scheduled_tokens": count}
                for request, count in zip(batch.requests, batch.num_tokens)
            ],
            "preempted_ids": [str(request.request_id) for request in decision.preempted],
            "predicted_seconds": None if batch is None else (
                self.batch_records[-1].end_time - self.batch_records[-1].start_time
            ),
        })
        self.arrivals_since_schedule = []
        return decision

    def on_batch_end(self, batch):
        before = [request.decode_generated for request in batch.requests]
        super().on_batch_end(batch)
        for request, count in zip(batch.requests, before):
            delta = request.decode_generated - count
            if delta not in (0, 1):
                raise ValueError("Expected single-token simulator emissions")
            if delta:
                self.emitted.setdefault(str(request.request_id), []).append(self.now)


class Arrivals:
    def __init__(self, workload, arrival_offsets):
        self.workload = workload
        self.arrival_offsets = arrival_offsets

    def generate(self):
        requests = {str(request.request_id): request for request in self.workload.generate()}
        for request_id, offset in self.arrival_offsets.items():
            request = requests[request_id]
            request.arrived_at = offset
            yield request


def load_run(folder, workload, expected, kind):
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    digest = sha256(workload.path.read_bytes()).hexdigest()
    if (manifest["capture_kind"] != kind or manifest["collector_median_slowdown"] > 0.02
            or manifest["workload_sha256"] != digest):
        raise ValueError(f"Invalid capture mode, workload hash, or collector slowdown at {folder}")
    timed = json.loads((folder / "timing.json").read_text(encoding="utf-8"))
    arrivals = dict(timed["arrivals"])
    offsets = list(arrivals.values())
    if (len(arrivals) != len(timed["arrivals"]) or arrivals.keys() != expected.keys()
            or offsets != sorted(offsets) or not all(math.isfinite(t) and t >= 0 for t in offsets)):
        raise ValueError(f"Invalid queue-entry offsets at {folder}")
    emitted, completed = emissions(timed["steps"], expected)
    decisions = [json.loads(line) for line in
                 (folder / "decisions.jsonl").read_text(encoding="utf-8").splitlines()]
    if len(decisions) != len(timed["steps"]):
        raise ValueError(f"Timing and diagnostic step counts differ at {folder}")
    previous = 0
    arrival_ids = list(arrivals)
    for record, (stop, started, _, outputs) in zip(decisions, timed["steps"]):
        if (not previous <= stop <= len(arrivals)
                or any(t > started for t in offsets[previous:stop])
                or [entry["request_id"] for entry in record["arrivals"]]
                != arrival_ids[previous:stop]
                or sorted(record["outputs"]) != sorted(outputs)):
            raise ValueError(f"Timing and diagnostic records diverge at step {record['step']}")
        previous = stop
    if previous != len(arrivals):
        raise ValueError(f"Unassigned arrivals at {folder}")
    return {"folder": folder, "manifest": manifest, "arrivals": arrivals, "timed": timed,
            "decisions": decisions, "metrics": summarize(arrivals, emitted, completed)}


def independent(workload, expected, run, base, scales):
    scheduler = VLLMReplicaScheduler()
    cache = ObservedKVCache(run["manifest"]["starting_free_blocks"], 16)
    sim = TimedSimulator(Arrivals(workload, run["arrivals"]), EventQueue(), scheduler,
                         cache, BatchPredictor(base, scales))
    started = perf_counter()
    sim.run()
    elapsed = perf_counter() - started
    verify_drain(sim, expected)
    for batch in sim.batch_records:
        if (len(batch.request_ids) > scheduler.MAX_BATCH_SIZE
                or sum(batch.scheduled_tokens) > scheduler.MAX_BATCH_TOKENS):
            raise ValueError("Simulator exceeded batch limits")
    if any(len(sim.emitted[request_id]) != count for request_id, count in expected.items()):
        raise ValueError("Simulator emitted the wrong number of tokens")
    completion = {str(request.request_id): request.completed_at for request in sim.completed_requests}
    metrics = summarize(run["arrivals"], sim.emitted, completion)
    first_difference = None
    for index, (actual, reference) in enumerate(zip(sim.decisions, run["decisions"]), start=1):
        expected_decision = {key: reference[key] for key in ("selected", "preempted_ids")}
        expected_decision["arrivals"] = [entry["request_id"] for entry in reference["arrivals"]]
        if any(actual[key] != value for key, value in expected_decision.items()):
            _, start, end, _ = run["timed"]["steps"][index - 1]
            first_difference = {"step": index, "simulator": actual, "reference": expected_decision,
                                "reference_step_seconds": end - start}
            break
    if first_difference is None and len(sim.decisions) != len(run["decisions"]):
        first_difference = {"simulator_calls": len(sim.decisions),
                            "reference_calls": len(run["decisions"])}
    return {"reference": run["metrics"], "simulator": metrics, "wall_seconds": elapsed,
            "errors": relative_errors(run["metrics"], metrics), "peak_blocks": cache.peak_blocks,
            "restored_blocks": cache.total_blocks, "first_difference": first_difference,
            "completed_requests": len(completion), "output_tokens": sum(expected.values())}


def reference_ranges(runs):
    return {metric: [min(run["metrics"][metric] for run in runs),
                     max(run["metrics"][metric] for run in runs)] for metric in LIMITS}


def variation_failures(runs):
    failures = {}
    for metric, limit in LIMITS.items():
        values = [run["metrics"][metric] for run in runs]
        center = median(values)
        if max(abs(value / center - 1) for value in values) > limit / 2:
            failures[metric] = values
    return failures


def calibrate(workload, expected, runs, base):
    raw_scales = {"prefill": 1.0, "decode": 1.0}
    data = {kind: [] for kind in raw_scales}
    for index, run in enumerate(runs):
        predictor = BatchPredictor(base, raw_scales)
        replay_capture(run["folder"], workload, predictor=predictor)
        nonempty = [(decision, end - start) for decision, (_, start, end, _)
                    in zip(run["decisions"], run["timed"]["steps"]) if decision["selected"]]
        for (kind, raw), (decision, step) in zip(predictor.estimates, nonempty, strict=True):
            data[kind].append((index, raw, decision["forward_seconds"], step))
    batch_summary = {}
    for kind, samples in data.items():
        errors = [raw / forward - 1 for _, raw, forward, _ in samples]
        batch_summary[kind] = {
            "count": len(samples), "median_signed_forward_error": median(errors),
            "p95_absolute_forward_error": p95([abs(error) for error in errors]),
            "median_forward_seconds": median(forward for _, _, forward, _ in samples),
            "median_step_seconds": median(step for _, _, _, step in samples),
        }
    evidence = {
        "development_sha256": sha256(workload.path.read_bytes()).hexdigest(),
        "limits": LIMITS,
        "metric_definitions": {
            "ttft": "first emission minus engine queue entry",
            "gap": "pooled consecutive token emission intervals",
            "latency": "completion minus engine queue entry",
            "output_tokens_per_second": "all emitted tokens divided by first queue entry to last completion",
            "quantiles": "linear interpolation",
        },
        "batch_summary": batch_summary, "development_reference_ranges": reference_ranges(runs),
        "development_reference_metrics": [run["metrics"] for run in runs],
        "variability_failures": variation_failures(runs),
        "reference_settings": reference_settings(runs[0]["manifest"]),
        "predictor_inputs": predictor_inputs(),
    }
    if evidence["variability_failures"]:
        return evidence
    scales = {kind: median(step / raw for index, raw, _, step in samples if index < 2)
              for kind, samples in data.items()}
    raw_validation = independent(workload, expected, runs[2], base, raw_scales)
    calibrated_validation = independent(workload, expected, runs[2], base, scales)
    selected = (worst_normalized_error(calibrated_validation["errors"])
                < worst_normalized_error(raw_validation["errors"]))
    evidence.update({
        "selected": "calibrated" if selected else "original",
        "scales": scales if selected else raw_scales, "candidate_scales": scales,
        "raw_validation": raw_validation, "calibrated_validation": calibrated_validation,
    })
    return evidence


def reference_settings(manifest):
    keys = ("image", "gpu", "model", "model_revision", "tokenizer_revision", "vllm",
            "torch", "cuda", "attention_backend", "engine_options", "prompt_token_id")
    return {**{key: manifest[key] for key in keys},
            "collector_format": manifest.get("collector_format", "per-output-tuples")}


def predictor_inputs():
    import numpy
    import pandas
    import sklearn

    return {
        "python": platform.python_version(),
        "numpy": numpy.__version__, "pandas": pandas.__version__, "sklearn": sklearn.__version__,
        "profile_hashes": {name: sha256((PROFILES / name).read_bytes()).hexdigest()
                           for name in ("mlp.csv", "attention.csv")},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("calibrate", "score"))
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    workload = CsvWorkload(args.csv)
    requests = list(workload.generate())
    expected = {str(request.request_id): request.output_tokens for request in requests}
    if len(requests) != 1000 or len(expected) != 1000:
        parser.error("Expected exactly 1,000 distinct requests")
    mode = "development" if args.mode == "calibrate" else "held-out"
    runs = [load_run(args.capture / f"run-{index}", workload, expected, mode)
            for index in range(1, 4)]
    settings = reference_settings(runs[0]["manifest"])
    if any(reference_settings(run["manifest"]) != settings for run in runs):
        parser.error("Capture configurations differ within this series")
    started = perf_counter()
    base = CachedPredictor(PROFILES)
    initialization_seconds = perf_counter() - started

    if args.mode == "calibrate":
        result = calibrate(workload, expected, runs, base)
        result["predictor_initialization_seconds"] = initialization_seconds
        result["collector_probe"] = runs[0]["manifest"]["collector_probe"]
        if result["variability_failures"]:
            output_path = args.report or args.capture / "development-summary.json"
            output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
            parser.exit(1, f"Warm reference variability exceeded limits: "
                           f"{result['variability_failures']}. Report: {output_path}\n")
        with args.freeze.open("x", encoding="utf-8") as output:
            json.dump(result, output, indent=2)
        print(f"Frozen {result['selected']} predictor: {result['scales']}")
        return

    if args.report is None:
        parser.error("--report is required in score mode")
    protocol = json.loads(args.freeze.read_text(encoding="utf-8"))
    digest = sha256(args.csv.read_bytes()).hexdigest()
    if (digest == protocol["development_sha256"] or protocol["limits"] != LIMITS
            or protocol["reference_settings"] != settings
            or protocol["predictor_inputs"] != predictor_inputs()):
        parser.error("Held-out workload or run configuration violates the frozen protocol")
    pairs = []
    for run in runs:
        replay_capture(run["folder"], workload)
        pairs.append(independent(workload, expected, run, base, protocol["scales"]))
    accepted = all(passes_timing(pair["errors"]) for pair in pairs)
    report = {
        "accepted": accepted, "workload_sha256": digest, "reference_settings": settings,
        "frozen_protocol": protocol, "reference_ranges": reference_ranges(runs),
        "pairs": pairs, "predictor_initialization_seconds": initialization_seconds,
        "collector_probe": runs[0]["manifest"]["collector_probe"],
    }
    with args.report.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2)
    print(f"Phase 04 timing {'passed' if accepted else 'missed limits'}. Report: {args.report}")
    raise SystemExit(0 if accepted else 1)


if __name__ == "__main__":
    main()
