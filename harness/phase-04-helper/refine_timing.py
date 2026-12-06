"""Fit and evaluate batch-shape corrections using separate development captures."""

import argparse
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
import json
from math import log1p, sqrt
from pathlib import Path
from statistics import median

import numpy as np

from compare_timing import (
    LIMITS, BatchPredictor, CachedPredictor, CsvWorkload, PROFILES, RequestPhase,
    emissions, independent, load_run, passes_timing, predictor_inputs, reference_ranges,
    reference_settings, replay_capture, summarize, variation_failures, worst_normalized_error,
)

ROOT = Path(__file__).resolve().parents[2]
WORKLOADS = ROOT / "data/workloads"
DEVELOPMENT = (
    ("phase-02-development.csv", "development-buffered", "development"),
    ("phase-04-held-out.csv", "held-out", "held-out"),
    ("phase-04-prefill-development.csv", "prefill-development-sxm4", "development"),
)
METHODS = ("frozen", "nearest-1", "nearest-5", "nearest-9", "phase-median")


def shape(batch):
    if batch.requests[0].phase is RequestPhase.PREFILL:
        lengths = batch.num_tokens
        return "prefill", tuple(map(log1p, (
            sum(lengths), sqrt(sum(tokens * tokens for tokens in lengths)), len(lengths),
        )))
    lengths = [request.prefill_processed + request.decode_generated for request in batch.requests]
    return "decode", tuple(map(log1p, (len(lengths), sum(lengths) / len(lengths), max(lengths))))


class ShapeRecorder(BatchPredictor):
    def __init__(self, base, scales):
        super().__init__(base, scales)
        self.shapes = []

    def estimate_seconds(self, batch):
        self.shapes.append(shape(batch))
        return super().estimate_seconds(batch)


class ShapeCorrection:
    def __init__(self, base, samples, method):
        self.base = base
        self.method = method
        self.points = {}
        self.ratios = {}
        for kind, rows in samples.items():
            self.points[kind] = np.array([row[0] for row in rows])
            self.ratios[kind] = np.array([row[1] for row in rows])

    @lru_cache(maxsize=4096)
    def ratio(self, kind, features):
        if self.method == "phase-median":
            return float(np.median(self.ratios[kind]))
        count = min(int(self.method.split("-")[1]), len(self.ratios[kind]))
        delta = self.points[kind] - np.array(features)
        distances = np.sum(delta ** 2, axis=1)
        nearest = np.argpartition(distances, count - 1)[:count]
        if distances[nearest].min() > 0.5 ** 2:
            return 1.0
        weights = 1.0 / np.maximum(np.sqrt(distances[nearest]), 0.02)
        return float(np.average(self.ratios[kind][nearest], weights=weights))

    def estimate_seconds(self, batch):
        duration = self.base.estimate_seconds(batch)
        if self.method == "frozen":
            return duration
        kind, features = shape(batch)
        return duration * self.ratio(kind, features)


def read_series(workload, folder, kind, settings):
    requests = list(workload.generate())
    expected = {str(request.request_id): request.output_tokens for request in requests}
    if len(requests) != 1000 or len(expected) != 1000:
        raise ValueError("Expected 1,000 distinct requests")
    runs = [load_run(folder / f"run-{index}", workload, expected, kind)
            for index in range(1, 4)]
    if any(reference_settings(run["manifest"]) != settings for run in runs):
        raise ValueError(f"Reference settings differ at {folder}")
    return expected, runs


def collect(workload, run, base, scales, observations):
    recorder = ShapeRecorder(base, scales)
    replay_capture(run["folder"], workload, predictor=recorder)
    durations = [end - start for decision, (_, start, end, _)
                 in zip(run["decisions"], run["timed"]["steps"], strict=True) if decision["selected"]]
    for (kind, features), (_, raw), measured in zip(
            recorder.shapes, recorder.estimates, durations, strict=True):
        observations[kind][features].append(measured / (raw * scales[kind]))


def mixed_inputs(run, expected):
    # The isolated calibration probes generate one token and precede the mixed segment.
    first_mixed_id = min(int(request_id) for request_id, count in expected.items() if count > 1)
    mixed_expected = {request_id: count for request_id, count in expected.items()
                      if int(request_id) >= first_mixed_id}
    arrivals = {request_id: offset for request_id, offset in run["arrivals"].items()
                if request_id in mixed_expected}
    emitted, completed = emissions(run["timed"]["steps"], expected)
    steps = run["timed"]["steps"]
    first = next(index for index, step in enumerate(steps) if step[1] >= min(arrivals.values()))
    if any(output[0] not in mixed_expected for _, _, _, outputs in steps[first:]
           for output in outputs):
        raise ValueError("Isolated probes overlapped the mixed segment")
    metrics = summarize(arrivals, {key: emitted[key] for key in arrivals},
                        {key: completed[key] for key in arrivals})
    return mixed_expected, {
        **run, "arrivals": arrivals, "metrics": metrics, "decisions": run["decisions"][first:],
        "timed": {"steps": steps[first:]},
    }


def fit(args, protocol, base):
    observations = {"prefill": defaultdict(list), "decode": defaultdict(list)}
    validation = []
    provenance = {}
    for csv_name, capture, kind in DEVELOPMENT:
        workload = CsvWorkload(WORKLOADS / csv_name)
        expected, runs = read_series(workload, args.artifacts / capture, kind,
                                     protocol["reference_settings"])
        scoring_runs = runs
        scoring_expected = expected
        if capture == "prefill-development-sxm4":
            segments = [mixed_inputs(run, expected) for run in runs]
            scoring_expected = segments[0][0]
            scoring_runs = [run for _, run in segments]
        failures = variation_failures(scoring_runs)
        if failures:
            raise ValueError(f"Warm reference variation exceeded limits in {capture}: {failures}")
        for run in runs[:2]:
            collect(workload, run, base, protocol["scales"], observations)
        validation.append((workload, scoring_expected, scoring_runs[2]))
        provenance[csv_name] = {
            "capture": capture, "sha256": sha256(workload.path.read_bytes()).hexdigest(),
            "fit_runs": [1, 2], "validation_run": 3,
            "reference_ranges": reference_ranges(scoring_runs),
        }
    samples = {kind: [(key, median(values)) for key, values in rows.items()]
               for kind, rows in observations.items()}
    comparisons = {}
    scores = {}
    for method in METHODS:
        predictor = ShapeCorrection(base, samples, method)
        comparisons[method] = {
            run["folder"].parent.name: independent(workload, expected, run, predictor, protocol["scales"])
            for workload, expected, run in validation
        }
        scores[method] = max(worst_normalized_error(pair["errors"])
                             for pair in comparisons[method].values())
        print(method, "worst normalized development error", round(scores[method], 3), flush=True)
    selected = min(scores, key=scores.get)
    frozen = {
        **protocol, "shape_method": selected, "shape_samples": samples,
        "development_sources": provenance, "development_scores": scores,
        "development_comparison": comparisons,
    }
    with args.candidate.open("x", encoding="utf-8") as output:
        json.dump(frozen, output, indent=2)
    print(f"Froze {selected} in {args.candidate}")


def score(args, protocol, base):
    workload = CsvWorkload(args.csv)
    digest = sha256(workload.path.read_bytes()).hexdigest()
    if (digest in {source["sha256"] for source in protocol["development_sources"].values()}
            or protocol["limits"] != LIMITS):
        raise ValueError("Workload or limits violate the frozen protocol")
    expected, runs = read_series(workload, args.capture, "held-out", protocol["reference_settings"])
    predictor = ShapeCorrection(base, protocol["shape_samples"], protocol["shape_method"])
    pairs = []
    for run in runs:
        replay_capture(run["folder"], workload)
        pairs.append(independent(workload, expected, run, predictor, protocol["scales"]))
    accepted = all(passes_timing(pair["errors"]) for pair in pairs)
    result = {
        "accepted": accepted, "workload_sha256": digest, "candidate": str(args.candidate),
        "shape_method": protocol["shape_method"], "reference_ranges": reference_ranges(runs),
        "pairs": pairs, "collector_probe": runs[0]["manifest"]["collector_probe"],
    }
    with args.report.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2)
    print(f"Phase 04 timing {'passed' if accepted else 'missed limits'}. Report: {args.report}")
    return accepted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fit", "score"))
    parser.add_argument("--artifacts", type=Path, default=ROOT / "artifacts/phase-04")
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--capture", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.mode == "fit" and args.candidate.exists():
        parser.error("Choose a fresh candidate path")
    if args.mode == "score" and (not all((args.csv, args.capture, args.report)) or args.report.exists()):
        parser.error("Score mode requires a CSV, capture, and fresh report path")
    protocol_path = args.artifacts / "frozen.json" if args.mode == "fit" else args.candidate
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if predictor_inputs() != protocol["predictor_inputs"]:
        parser.error("Predictor inputs differ from the frozen protocol")
    base = CachedPredictor(PROFILES)
    if args.mode == "fit":
        fit(args, protocol, base)
    else:
        raise SystemExit(0 if score(args, protocol, base) else 1)


if __name__ == "__main__":
    main()
