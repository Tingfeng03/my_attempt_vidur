from collections import Counter, defaultdict
import json
from pathlib import Path
import runpy
import sys
import unittest
from unittest.mock import patch

from simulator.kv_cache import V1KVCacheAllocator
from simulator.models import V1Request, V1RequestPhase
from simulator.replica_scheduler import V1Scheduler


HARNESS = Path(__file__).resolve().parents[1] / "harness"
with patch.object(sys, "path", [str(HARNESS / "phase-10-helper"),
                               str(HARNESS / "phase-09-helper"), *sys.path]):
    fixtures = runpy.run_path(str(HARNESS / "phase-10-helper/fixtures_v1.py"))
    evidence = runpy.run_path(str(HARNESS / "phase-10-helper/capture_evidence.py"))
coverage = runpy.run_path(str(HARNESS / "phase-10-helper/batch_coverage.py"))
cases_for = fixtures["cases_for"]
verify_case = coverage["verify_case"]


def request_state(status, computed, outputs=0):
    return dict(status=status, computed_tokens=computed, output_tokens=outputs)


def record(step, before, after, selected, *, emitted=None, releases=None):
    result = dict(step=step, before_schedule=dict(requests=before),
                  after_schedule=dict(requests=after), selected=selected,
                  emitted={} if emitted is None else emitted)
    if releases is not None:
        result["releases"] = releases
    return result


class Phase10ExperimentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.splits = {split: cases_for(split) for split in ("development", "reserved")}

    def test_split_definitions_are_repeatable_and_controlled_shapes_do_not_overlap(self):
        freeze = fixtures["freeze_definitions"]
        self.assertEqual(freeze(self.splits), freeze({split: cases_for(split) for split in self.splits}))
        realized_designs = {}
        for split, cases in self.splits.items():
            pairs = defaultdict(list)
            for case in cases:
                if "pair" in case:
                    pairs[case["pair"]].append(case)
            self.assertEqual(len(pairs), 18 if split == "development" else 14)
            for pair in pairs.values():
                self.assertEqual({case["side"] for case in pair}, {"base", "variant"})
                self.assertTrue(all(case["repetitions"] >= 3 for case in pair))
                left, right = (case["expected"]["shape"] for case in pair)
                family = pair[0]["family"]
                if family in ("uncached", "continuation", "decode-context", "cached"):
                    self.assertEqual(len(left), len(right))
                if family in ("cached", "continuation"):
                    self.assertEqual([q for _, q, _, _ in left], [q for _, q, _, _ in right])
                if family == "decode-concurrency":
                    self.assertEqual(set(left), set(right))
                if family == "mixed":
                    self.assertEqual(sum(q for _, q, _, _ in left), sum(q for _, q, _, _ in right))
                    self.assertEqual({(op, c) for op, _, c, _ in left},
                                     {(op, c) for op, _, c, _ in right})
                if family == "prefill-context-assignment":
                    self.assertEqual([q for _, q, _, _ in left], [q for _, q, _, _ in right])
                    self.assertEqual(sum(c for _, _, c, _ in left), sum(c for _, _, c, _ in right))
                    self.assertNotEqual(sum(q*c for _, q, c, _ in left),
                                        sum(q*c for _, q, c, _ in right))
                if family == "decode-context-distribution":
                    self.assertEqual(len(left), len(right))
                    self.assertEqual(sum(c for _, _, c, _ in left), sum(c for _, _, c, _ in right))
                    self.assertNotEqual(max(c for _, _, c, _ in left), max(c for _, _, c, _ in right))
            realized_designs[split] = {tuple(sorted(case["expected"]["shape"]))
                                       for case in cases if "expected" in case}
        self.assertFalse(realized_designs["development"] & realized_designs["reserved"])
        reserved = self.splits["reserved"][0]
        self.assertEqual(len(reserved["workload"]), 1000)
        self.assertEqual(reserved["repetitions"], 3)

    def test_pair_controls_and_minimum_planned_coverage(self):
        for split, cases in self.splits.items():
            with self.subTest(split=split):
                counts = Counter()
                for case in cases:
                    if "expected" not in case:
                        continue
                    shape = case["expected"]["shape"]
                    ops = {part[0] for part in shape}
                    if len(ops) == 2:
                        kind = "mixed"
                        self.assertEqual(len({ctx for op, _, ctx, _ in shape if op == "decode"}), 1)
                    elif ops == {"decode"}:
                        kind = "decode"
                        self.assertTrue(all(q == 1 for _, q, _, _ in shape))
                    else:
                        kind = "cached-prefill" if any(part[3] for part in shape) else "uncached-prefill"
                    counts[kind] += case["repetitions"]
                self.assertTrue(all(counts[kind] >= 30 for kind in coverage["CLASSES"]))

    def test_cpu_dispatch_realizes_each_planned_target(self):
        for split, cases in self.splits.items():
            for case in cases:
                if "expected" not in case:
                    continue
                with self.subTest(split=split, name=case["name"]):
                    options = case["options"]
                    scheduler = V1Scheduler(options["slots"], options["budget"],
                                            V1KVCacheAllocator(7500, 16))
                    pending = iter(case["workload"])
                    apc = {}
                    for index in range(case["expected"]["step"]):
                        intake = options["arrivals"]
                        for _ in range(intake[index] if index < len(intake) else 0):
                            row = next(pending)
                            scheduler.add_request(V1Request(
                                int(row["request_id"]), row["arrival_seconds"], row["prompt_tokens"],
                                row["output_tokens"], prompt_token_ids=tuple(row["prompt_token_ids"]),
                            ))
                        waiting = {req.request_id for req in scheduler.waiting
                                   if req.status == V1RequestPhase.WAITING}
                        batch = scheduler.schedule()
                        self.assertIsNotNone(batch)
                        shape = []
                        for req, q, c, output in zip(
                            batch.requests, batch.num_tokens, batch.computed_before,
                            batch.output_before, strict=True,
                        ):
                            if req.request_id in waiting:
                                apc[req.request_id] = c
                            decode = output and c == req.prompt_tokens + output - 1 and q == 1
                            operation = "decode" if decode else "prefill"
                            shape.append((operation, q, c, apc[req.request_id]))
                        output_ids = dict.fromkeys((req.request_id for req in batch.requests), 0)
                        scheduler.on_batch_end(batch, output_ids)
                    self.assertCountEqual(shape, case["expected"]["shape"])

    def test_cached_continuation_retains_apc_and_one_token_tail_is_prefill(self):
        rows = [dict(request_id=0, prompt_tokens=25)]
        records = [
            record(1, {"0": request_state("WAITING", 0)}, {"0": request_state("RUNNING", 24)},
                   [["0", 8]]),
            record(2, {"0": request_state("RUNNING", 24)}, {"0": request_state("RUNNING", 25)},
                   [["0", 1]], emitted={"0": 1}),
        ]
        case = dict(name="tail", family="cached", workload=rows,
                    expected=dict(step=2, shape=[("prefill", 1, 24, 16)]))
        self.assertEqual(verify_case(case, records), [2])
        self.assertEqual(records[1]["batch_class"], "cached-prefill")
        work = records[1]["request_work"][0]
        self.assertTrue(work["continuation"])
        self.assertTrue(work["short_chunk"])
        self.assertEqual(work["repeated_tokens"], 0)
        case["expected"]["shape"] = [("prefill", 1, 24, 0)]
        with self.assertRaisesRegex(ValueError, "tail call 2"):
            verify_case(case, records)

    def test_continuation_rejects_missing_earlier_chunk(self):
        case = dict(name="continuation", family="continuation",
                    workload=[dict(request_id=0, prompt_tokens=256)],
                    expected=dict(step=2, shape=[("prefill", 128, 128, 0)]))
        first = record(1, {"0": request_state("WAITING", 0)},
                       {"0": request_state("RUNNING", 128)}, [["0", 128]])
        second = record(2, {"0": request_state("RUNNING", 128)},
                        {"0": request_state("RUNNING", 256)}, [["0", 128]])
        self.assertEqual(verify_case(case, [first, second]), [2])
        with self.assertRaisesRegex(ValueError, "running context"):
            verify_case(case, [dict(first, selected=[]), second])

    def test_resume_validation_rejects_invalid_timing_trace_and_cache_evidence(self):
        case = dict(name="test", workload=[dict(request_id=0, output_tokens=1)],
                    options=dict(capacity=None, arrivals=[1], overlap={2: 4, 12: 8}))
        drained = dict(free_blocks=10, drained=True)
        cold = dict(drained, cached_blocks=0)
        snapshot = dict(free_blocks=10, running=[], waiting=[], requests={})
        manifest = dict(
            scenario="test", dataset="development", workload=case["workload"],
            workload_sha256=fixtures["digest"]([case["workload"], [1]]),
            fixture=json.loads(json.dumps(case["options"])), total_calls=1,
            timing_workload_seconds=0.02, completed_requests=1, batchless_calls=[],
            effective=dict(usable_kv_blocks=10), initial=cold, diagnostic_start=cold,
            timing_drain=drained, diagnostic_drain=drained, diagnostic_initial=snapshot,
        )
        records = [dict(step=1, arrivals=["0"], selected=[["0", 1]], emitted={"0": 1},
                        completed={"0": 1}, step_wall_seconds=0.01, active_step_seconds=0.01,
                        forward_seconds=0.012, outside_forward_seconds=0.01 - 0.012,
                        after_step=snapshot)]
        validate_capture = evidence["validate_capture"]
        validate_capture("development", case, manifest, records)
        for field, value, message in (
            ("step", 2, "out of sequence"),
            ("active_step_seconds", -1, "Invalid measured duration"),
            ("forward_seconds", float("nan"), "Invalid measured duration"),
            ("completed", {}, "Completion IDs"),
            ("after_step", dict(snapshot, running=["0"]), "diagnostic final state"),
        ):
            with self.subTest(field=field):
                with self.assertRaisesRegex(ValueError, message):
                    validate_capture("development", case, manifest, [dict(records[0], **{field: value})])

        for field, value, message in (
            ("workload_sha256", "wrong", "digest"),
            ("total_calls", 2, "missing engine calls"),
            ("timing_drain", dict(drained, drained=False), "drain"),
        ):
            with self.subTest(field=field):
                with self.assertRaisesRegex(ValueError, message):
                    validate_capture("development", case, dict(manifest, **{field: value}), records)

    def test_informative_pair_requires_both_size_and_disjoint_ranges(self):
        report = evidence["compare_pair_timings"]({
            "large-and-disjoint": dict(base=[1, 1.01, 1.02], variant=[1.2, 1.21, 1.22]),
            "large-with-overlap": dict(base=[1, 1.01, 1.2], variant=[1.1, 1.21, 1.22]),
            "small-and-disjoint": dict(base=[1, 1.01, 1.02], variant=[1.03, 1.04, 1.045]),
        })
        self.assertTrue(report["large-and-disjoint"]["informative"])
        self.assertFalse(report["large-with-overlap"]["informative"])
        self.assertFalse(report["small-and-disjoint"]["informative"])

    def test_repetitions_increment_observations_without_inflating_shape_count(self):
        samples = defaultdict(dict)
        batch = dict(step=3, batch_class="cached-prefill", request_work=[
            dict(operation="prefill", query_tokens=64, prior_context=128, apc_tokens=128)
        ])
        for run in ("base-r1", "base-r2", "base-r3"):
            coverage["add_coverage"](samples, run, [batch], [3])
        stats = coverage["summarize_coverage"](samples)["cached-prefill"]
        self.assertEqual((stats["observations"], stats["distinct_shapes"]), (3, 1))
        self.assertEqual(stats["witnesses"][0]["first"], ["base-r1", 3])

    def test_recomputation_measures_only_positions_below_high_water(self):
        rows = [dict(request_id=7, prompt_tokens=33)]
        records = [
            record(1, {"7": request_state("WAITING", 0)}, {"7": request_state("RUNNING", 33)},
                   [["7", 33]], emitted={"7": 1}, releases=[]),
            record(2, {"7": request_state("RUNNING", 33, 1)},
                   {"7": request_state("RUNNING", 34, 1)}, [["7", 1]],
                   emitted={"7": 1}, releases=[]),
            record(3, {"7": request_state("RUNNING", 34, 2)},
                   {"7": request_state("PREEMPTED", 0, 2)}, [], releases=[{"victim": "7"}]),
            record(4, {"7": request_state("PREEMPTED", 0, 2)},
                   {"7": request_state("RUNNING", 35, 2)}, [["7", 3]], releases=[]),
        ]
        self.assertEqual(verify_case(dict(workload=rows, family="recomputation"), records), [4])
        work = records[-1]["request_work"][0]
        self.assertEqual((work["high_water_before"], work["prior_context"], work["repeated_tokens"]),
                         (34, 32, 2))
        self.assertEqual((work["output_before"], work["release_step"]), (2, 3))
