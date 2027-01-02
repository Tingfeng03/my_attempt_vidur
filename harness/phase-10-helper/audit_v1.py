"""Audit the uncorrected V1 estimator inputs on saved development captures."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from hashlib import sha256
import json
from math import isqrt
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "harness/phase-09-helper")]

from batch_coverage import verify_case
from capture_evidence import validate_capture
from fixtures_v1 import cases_for, digest, freeze_definitions
from simulator.models import V1Batch, V1Request
from simulator.predictor import RandomForestPredictor


PROFILING = ROOT / "data/profiling/a100/llama2-7b"
CATEGORIES = ("exact", "unseen_in_range", "outside_range")


class OperatorCoverage:
    def __init__(self, rows):
        features = rows.iloc[:, :-1]
        self.names = tuple(features.columns)
        self.target = rows.columns[-1]
        self.row_count = len(rows)
        self.combinations = {tuple(map(int, row))
                             for row in features.itertuples(index=False, name=None)}
        self.ranges = {name: (int(features[name].min()), int(features[name].max()))
                       for name in self.names}

    def classify(self, features):
        combination = tuple(features[name] for name in self.names)
        if combination in self.combinations:
            return "exact", []
        outside = [name for name, (low, high) in self.ranges.items()
                   if not low <= features[name] <= high]
        return ("outside_range" if outside else "unseen_in_range"), outside

    def describe(self):
        return dict(features=self.names, target=self.target, training_rows=self.row_count,
                    observed_combinations=sorted(self.combinations), ranges=self.ranges)


def trace_batch(prompt_lengths, record):
    """Reconstruct the dispatch snapshot, including APC accepted at admission."""
    requests, tokens, computed, outputs = [], [], [], []
    for request_id, scheduled in record["selected"]:
        before = record["before_schedule"]["requests"][request_id]
        after = record["after_schedule"]["requests"][request_id]
        requests.append(V1Request(int(request_id), 0, *prompt_lengths[request_id]))
        tokens.append(scheduled)
        computed.append(after["computed_tokens"] - scheduled)
        outputs.append(before["output_tokens"])
    return V1Batch(requests, tokens, tuple(computed), tuple(outputs))


def development_batches(capture, index):
    """Yield the frozen scored steps with their original run and call IDs."""
    frozen = json.loads((capture / "fixture-definitions.json").read_text(encoding="utf-8"))
    cases = cases_for("development")
    if (index["dataset"] != "development" or index["fixture_definitions_sha256"] != digest(frozen)
            or frozen["development"] != freeze_definitions({"development": cases})["development"]):
        raise ValueError("Development capture index differs from the frozen definition")
    expected = {f"{case['name']}-r{rep}" for case in cases
                for rep in range(1, case["repetitions"] + 1)}
    indexed = {row["run"]: row for row in index["runs"]}
    if indexed.keys() != expected or len(indexed) != len(index["runs"]):
        raise ValueError("Capture index contains missing or duplicate development runs")

    for case in cases:
        prompts = {str(row["request_id"]): (row["prompt_tokens"], row["output_tokens"])
                   for row in case["workload"]}
        for rep in range(1, case["repetitions"] + 1):
            run = f"{case['name']}-r{rep}"
            target = capture / run
            try:
                manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
                with (target / "decisions.jsonl").open(encoding="utf-8") as stream:
                    records = [json.loads(line) for line in stream]
                validate_capture("development", case, manifest, records)
                steps = verify_case(case, records)
                if (manifest["repetition"] != rep or manifest["definition_sha256"] != digest(case)
                        or steps != manifest["scored_steps"] or len(steps) != indexed[run]["scored_steps"]):
                    raise ValueError("Scored calls or repetition differ from the frozen capture")
                for step in steps:
                    record = records[step - 1]
                    yield run, case["family"], record, trace_batch(prompts, record)
            except (OSError, KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{run}: {error}") from error


def audit(capture, profiling):
    index = json.loads((capture / "manifest.json").read_text(encoding="utf-8"))
    operators = {name: OperatorCoverage(rows) for name, rows
                 in RandomForestPredictor.training_rows(profiling).items()}
    batches = []
    counts = defaultdict(Counter)
    for run, family, record, batch in development_batches(capture, index):
        features = RandomForestPredictor.v1_features(batch, operators)
        work = record["request_work"]
        if len(features.requests) != len(work) or any(
            (str(row.request_id), row.operation, row.scheduled_tokens, row.prior_context, row.output_before)
            != (witness["request_id"], witness["operation"], witness["query_tokens"],
                witness["prior_context"], witness["output_before"])
            for row, witness in zip(features.requests, work)
        ):
            raise ValueError(f"{run} call {record['step']}: feature mapping differs from coverage evidence")

        prefill = [row for row in features.requests if row.operation == "prefill"]
        decode = [row for row in features.requests if row.operation == "decode"]
        prefill_tokens = sum(row.scheduled_tokens for row in prefill)
        inputs = features.operator_inputs
        flags = {}
        for name, values in inputs.items():
            category, outside = operators[name].classify(values)
            flags[name] = dict(category=category, outside_features=outside)
        category = max((flag["category"] for flag in flags.values()), key=CATEGORIES.index)
        batch_class = record["batch_class"]
        group = family if family in ("continuous", "recomputation") else "controlled"
        counts[group, batch_class][category] += 1
        batches.append(dict(
            run=run, call=record["step"], family=family, batch_class=batch_class,
            category=category, operator_coverage=flags, operator_inputs=inputs,
            multi_request_prefill=len(prefill) > 1, mixed=bool(prefill and decode),
            total_scheduled_tokens=features.total_scheduled_tokens,
            prefill_tokens=prefill_tokens, decode_tokens=features.total_scheduled_tokens - prefill_tokens,
            prefill_aggregate_chunk_tokens=isqrt(inputs["attn_prefill"]["prefill_chunk_size_squared"])
            if prefill else None,
            decode_mean_context_including_query=sum(row.prior_context + 1 for row in decode) / len(decode)
            if decode else None,
            requests=[asdict(row) | dict(apc_tokens=witness["apc_tokens"],
                                         repeated_tokens=witness["repeated_tokens"])
                      for row, witness in zip(features.requests, work, strict=True)],
        ))
    return dict(
        dataset="development", fixture_definitions_sha256=index["fixture_definitions_sha256"],
        profiling_sha256={name: sha256((profiling / name).read_bytes()).hexdigest()
                          for name in ("mlp.csv", "attention.csv")},
        operators={name: coverage.describe() for name, coverage in operators.items()},
        summary=[dict(group=group, batch_class=batch_class, counts=dict(count))
                 for (group, batch_class), count in sorted(counts.items())],
        batches=batches,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = audit(args.capture, PROFILING)
        with args.report.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, separators=(",", ":"))
            stream.write("\n")
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f"V1 profiling audit failed: {error}\n")
    for row in report["summary"]:
        print(row["group"], row["batch_class"], row["counts"])
    print(f"Audited {len(report['batches'])} scored calls. Report saved to {args.report}")


if __name__ == "__main__":
    main()
