"""Check development fixtures and their reference coverage gate on CPU."""

from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch


class PrefixDevelopmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        harness = Path(__file__).resolve().parents[1] / "harness"
        cls.paths = [str(harness / f"phase-{phase}-helper") for phase in ("08", "09", "06")]
        sys.path[:0] = cls.paths

    @classmethod
    def tearDownClass(cls):
        for path in cls.paths:
            sys.path.remove(path)

    def test_fixtures_preserve_source_rows_and_use_intended_overlap(self):
        from development_fixtures import DEFAULT_CSV, SCENARIOS, development_fixture, read_rows

        original = read_rows(DEFAULT_CSV)
        for scenario, group_count in zip(SCENARIOS, (1000, 8, 16), strict=True):
            with self.subTest(scenario=scenario):
                workload, options, groups = development_fixture(scenario)
                self.assertEqual([dict(row, prompt_token_ids=tokens["prompt_token_ids"])
                                  for row, tokens in zip(original, workload, strict=True)], workload)
                self.assertEqual({len(row["prompt_token_ids"]) for row in workload}, {128, 256, 512, 768})
                overlap = options["overlap"]
                self.assertEqual(len(overlap), group_count)
                first_blocks = {group: set() for group in overlap}
                for row in workload:
                    first_blocks[groups[row["request_id"]]].add(row["prompt_token_ids"][:16])
                self.assertTrue(all(len(blocks) == 1 for blocks in first_blocks.values()))
                self.assertEqual(len({next(iter(blocks)) for blocks in first_blocks.values()}), group_count)
                expected_depths = {"unrelated": {0}, "shared-system": {64}, "long-prefix": {96, 192, 384, 512}}
                self.assertEqual({entry["observed_prefix_tokens"] for entry in overlap.values()},
                                 expected_depths[scenario])
                if scenario == "shared-system":
                    self.assertTrue(all(entry["prompt_lengths"] == [128, 256, 512, 768]
                                        for entry in overlap.values()))

    def test_no_reuse_trace_fails_sharing_coverage(self):
        from verify_development import development_coverage
        from verify_v1 import compare

        workload = [dict(request_id=i, output_tokens=1) for i in (1, 2)]
        record = dict(step=1, arrivals=["1", "2"], selected=[["1", 65], ["2", 65]],
                      releases=[], evictions=[], completed={"1": 1, "2": 1},
                      before_schedule={"requests": {"1": {"status": "WAITING"}, "2": {"status": "WAITING"}}},
                      after_schedule={"requests": {"1": {"computed_tokens": 65}, "2": {"computed_tokens": 65}}})
        groups = {1: "common", 2: "common"}
        overlap = {"common": {"observed_prefix_tokens": 64}}
        with self.assertRaisesRegex(ValueError, "shared-system reference cross-request reuse witness"):
            development_coverage("shared-system", [record], [record["arrivals"]],
                                 workload, groups, overlap, compare)

    def test_replay_uses_source_id_for_nonzero_request(self):
        from verify_pressure import replay_calls
        from verify_v1 import compare

        workload = [dict(request_id=18, arrival_seconds=0.0, prompt_tokens=1,
                         output_tokens=1, prompt_token_ids=(32,))]
        initial = dict(free_blocks=2, free_order=[0, 1], running=[], waiting=[], requests={})
        waiting = dict(status="WAITING", computed_tokens=0, output_tokens=0, block_ids=[[]])
        running = dict(status="RUNNING", computed_tokens=1, output_tokens=0, block_ids=[[0]])
        record = dict(
            step=1, arrivals=["18"], selected=[["18", 1]], releases=[], evictions=[],
            before_schedule=dict(initial, waiting=["18"], requests={"18": waiting}),
            after_schedule=dict(free_blocks=1, free_order=[1], running=["18"], waiting=[],
                                requests={"18": running}),
            emitted_token_ids={"18": 45}, emitted={"18": 1}, completed={"18": 1},
            after_step=dict(initial, free_order=[1, 0]),
        )
        calls = replay_calls("nonzero-id", {"initial": initial}, [record], workload,
                             dict(capacity=2, slots=1, budget=16), compare)
        self.assertEqual(calls, 1)

        for fault, diagnostic in (
            ("block", r"call 1 after_schedule.requests.18.block_ids mismatch"),
            ("emission", r"call 1 after_step.emitted_token_ids.18 mismatch"),
            ("trailing", r"call 2 before_schedule.workload_already_complete mismatch"),
        ):
            with self.subTest(fault=fault):
                records = [deepcopy(record)]
                if fault == "block":
                    records[0]["after_schedule"]["requests"]["18"]["block_ids"] = [[999]]
                elif fault == "emission":
                    records[0].update(emitted_token_ids={}, emitted={})
                else:
                    records.append(dict(step=2, arrivals=[], selected=[], releases=[], emitted={}, completed={}))
                with self.assertRaisesRegex(ValueError, diagnostic):
                    replay_calls("nonzero-id", {"initial": initial}, records, workload,
                                 dict(capacity=2, slots=1, budget=16), compare)

    def test_completed_trace_rejects_idle_tail_even_if_manifest_agrees(self):
        from verify_development import validated_records
        from verify_v1 import compare

        workload = [dict(request_id=1, output_tokens=1)]
        records = [
            dict(step=1, arrivals=["1"], selected=[["1", 16]], completed={"1": 1}),
            dict(step=2, arrivals=[], selected=[], completed={}),
        ]
        with self.assertRaisesRegex(ValueError, r"call 2 before_schedule.workload_already_complete"):
            list(validated_records("idle-tail", records, [["1"], []], workload, compare))

    def test_stress_workload_has_hierarchy_and_distinct_locality(self):
        from development_fixtures import DEFAULT_CSV, read_rows
        from stress_fixture import stress_fixture

        workload, options = stress_fixture()
        self.assertEqual(workload, stress_fixture()[0])
        self.assertEqual(read_rows(DEFAULT_CSV), [
            {key: value for key, value in row.items() if key != "prompt_token_ids"} for row in workload
        ])
        audit = options["audit"]
        self.assertEqual(audit["pattern_counts"],
                         {"unrelated": 200, "system": 300, "hierarchy": 300, "long": 200})
        self.assertTrue({64, 101, 117, 509}.issubset(audit["shared_depth_pairs"]))
        gaps = audit["median_return_gap"]
        self.assertLess(gaps["hot"], gaps["warm"])
        self.assertLess(gaps["warm"], gaps["cold"])
        self.assertGreater(audit["arrival_groups_with_hot_bursts"], 0)

    def test_stress_rejects_a_false_trial_qualification(self):
        from stress_metrics import summarize_stress_trial
        import verify_stress
        from verify_v1 import compare

        workload = [dict(request_id=1, prompt_tokens=64, output_tokens=1),
                    dict(request_id=2, prompt_tokens=64, output_tokens=1)]
        root = Path("unused-stress-test-root")
        capacities = (4, 3)
        records = {}
        files = {}
        trials = []
        for capacity in capacities:
            order = list(range(capacity))
            waiting = dict(status="WAITING", output_tokens=0)
            shared = dict(computed_tokens=32, block_ids=[[0]])
            calls = [
                dict(step=1, arrivals=["1", "2"], selected=[["1", 32], ["2", 16]],
                     before_schedule={"requests": {"1": waiting, "2": waiting}},
                     after_schedule={"requests": {"1": shared, "2": shared}},
                     after_step={}, releases=[], evictions=[], completed={}),
                dict(step=2, arrivals=[], selected=[], completed={},
                     before_schedule={"requests": {"1": shared}},
                     after_schedule={"requests": {}}, after_step={},
                     releases=[{"victim": "1"}], evictions=[0]),
                dict(step=3, arrivals=[], selected=[["1", 64]],
                     before_schedule={"requests": {"1": dict(waiting, status="PREEMPTED")}},
                     after_schedule={"requests": {"1": dict(computed_tokens=64, block_ids=[[1]])}},
                     after_step=dict(running=[], waiting=[], requests={}, free_blocks=capacity, free_order=order),
                     releases=[], evictions=[], completed={"1": 1, "2": 1}),
            ]
            directory = root / str(capacity)
            records[directory / "decisions.jsonl"] = calls
            files[directory / "manifest.json"] = json.dumps(dict(
                initial={"free_order": order}, actual_enqueue_groups=[call["arrivals"] for call in calls],
            ))
            trials.append(summarize_stress_trial(calls, workload, capacity, order))
        self.assertTrue(all(trial["qualifies"] for trial in trials))
        trials[0]["qualifies"] = False
        files[root / "selection.json"] = json.dumps(dict(
            trials=trials, selected_capacity=3, workload_sha256=verify_stress.workload_digest(workload, None),
        ))

        with (
            patch.object(verify_stress, "TRIAL_CAPACITIES", capacities),
            patch.object(verify_stress, "stress_fixture", return_value=(workload, {})),
            patch.object(verify_stress, "check_scale_manifest"),
            patch.object(verify_stress, "read_records", side_effect=records.__getitem__),
            patch.object(Path, "read_text", autospec=True, side_effect=lambda path, **_: files[path]),
            patch.object(verify_stress, "replay_calls") as replay,
        ):
            with self.assertRaisesRegex(ValueError, r"prefix-stress trial 4\.qualifies mismatch"):
                verify_stress.verify_stress(root, None, compare)
            replay.assert_not_called()

    def test_stress_recomputation_tracks_progress_across_multiple_preemptions(self):
        from stress_metrics import summarize_stress_trial

        workload = [dict(request_id=1, prompt_tokens=80, output_tokens=2)]
        records = []
        for previous, reused, scheduled in [(80, 16, 16), (32, 32, 49)]:
            records.append(dict(
                step=len(records) + 1, selected=[], releases=[{"victim": "1"}], evictions=[], completed={},
                before_schedule={"requests": {"1": {"computed_tokens": previous}}},
                after_schedule={"requests": {}}, after_step={},
            ))
            records.append(dict(
                step=len(records) + 1, selected=[["1", scheduled]], releases=[], evictions=[], completed={},
                before_schedule={"requests": {"1": {"status": "PREEMPTED", "output_tokens": 1}}},
                after_schedule={"requests": {"1": {"computed_tokens": reused + scheduled, "block_ids": [[]]}}},
                after_step={},
            ))
        counts = summarize_stress_trial(records, workload, 6, list(range(6)))["counts"]
        self.assertEqual(counts["repeated_victims"], 1)
        self.assertEqual(counts["resumptions_with_recomputation"], 2)
