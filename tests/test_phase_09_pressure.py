"""CPU regressions for Phase 09 pressure behavior and diagnostics."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from simulator.kv_cache import V1KVCacheAllocator
from simulator.models import V1Request
from simulator.replica_scheduler import V1Scheduler


class PrefixPressureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        harness = Path(__file__).resolve().parents[1] / "harness"
        cls.paths = [str(harness / f"phase-{phase}-helper") for phase in ("08", "09", "06")]
        sys.path[:0] = cls.paths

    @classmethod
    def tearDownClass(cls):
        for path in cls.paths:
            sys.path.remove(path)

    def test_generated_blocks_are_eligible_on_readmission(self):
        cache = V1KVCacheAllocator(7, 16)
        request = V1Request(0, 0.0, 64, 40, prompt_token_ids=tuple(range(64)),
                            num_output_tokens=33, output_token_ids=list(range(64, 97)))
        cache.reserve(request, 96)
        cache.cache_full_blocks(request, 0, 96)
        blocks = list(cache.get_block_ids(0))
        cache.release(request)
        self.assertEqual(cache.get_computed_blocks(request), (blocks, 96))
        request.output_token_ids.pop()
        request.num_output_tokens -= 1
        self.assertEqual(cache.get_computed_blocks(request), (blocks[:5], 80))

    def test_rejected_readmission_is_atomic(self):
        from verify_pressure import rejected_readmission
        from verify_v1 import compare

        rejected_readmission(compare)

    def test_rejected_readmission_detects_running_queue_reorder(self):
        from verify_pressure import rejected_readmission
        from verify_v1 import compare

        schedule = V1Scheduler.schedule

        def reorder_after_rejection(scheduler):
            batch = schedule(scheduler)
            if batch is None and scheduler.waiting:
                scheduler.running.reverse()
            return batch

        with patch.object(V1Scheduler, "schedule", reorder_after_rejection):
            with self.assertRaisesRegex(ValueError, r"rejected readmission state\.running mismatch"):
                rejected_readmission(compare)

    def test_replay_detects_corrupted_output_history_and_batch_context(self):
        from pressure_fixtures import fixture
        from verify_pressure import (
            cpu_state, make_requests, make_scheduler, observe_transitions, replay, selected_items,
        )
        from verify_v1 import compare

        name = "shared-release"
        workload, options = fixture(name)
        scheduler = make_scheduler(options)
        requests = make_requests(workload)
        names = list(requests)
        observed = observe_transitions(scheduler, names)
        manifest = {"initial": cpu_state(scheduler, names)}
        records = []
        for step, arrivals in ((1, names), (2, [])):
            for request in arrivals:
                scheduler.add_request(requests[request])
            before = cpu_state(scheduler, names)
            for entries in observed.values():
                entries.clear()
            batch = scheduler.schedule()
            record = dict(step=step, arrivals=arrivals, before_schedule=before,
                          after_schedule=cpu_state(scheduler, names),
                          selected=selected_items(batch, names),
                          releases=list(observed["releases"]), evictions=list(observed["evictions"]))
            if step == 1:
                emissions = {"0": 101, "1": 102}
                scheduler.on_batch_end(batch, {0: 101, 1: 102})
                record.update(emitted_token_ids=emissions, emitted={"0": 1, "1": 1}, completed={},
                              after_step=cpu_state(scheduler, names))
            records.append(record)

        preempt = V1Scheduler._preempt

        def corrupt_output(scheduler, victim):
            preempt(scheduler, victim)
            victim.output_token_ids[-1] ^= 1

        schedule = V1Scheduler.schedule

        def corrupt_context(scheduler):
            batch = schedule(scheduler)
            batch.computed_before = (0,) * len(batch.requests)
            return batch

        for method, fault, diagnostic in (
            ("_preempt", corrupt_output, r"call 2 after_schedule\.output_history\.1 mismatch"),
            ("schedule", corrupt_context, r"call 1 after_schedule\.computed_before mismatch"),
        ):
            with self.subTest(method=method), patch.object(V1Scheduler, method, fault):
                with self.assertRaisesRegex(ValueError, diagnostic):
                    replay(name, manifest, records, workload, options, compare)

    def test_pressure_diagnostics_report_missing_witness_and_first_mismatch(self):
        from verify_pressure import coverage, replay
        from pressure_fixtures import fixture
        from verify_v1 import compare

        name = "shared-release"
        workload, options = fixture(name)
        record = dict(step=1, arrivals=["0", "1"], selected=[], releases=[], evictions=[],
                      before_schedule={}, after_schedule={})
        with self.assertRaisesRegex(ValueError, "shared-release reference coverage witness"):
            coverage(name, [record], {}, compare)
        record["arrivals"].reverse()
        with self.assertRaisesRegex(ValueError, "shared-release call 1 arrivals mismatch"):
            replay(name, {}, [record], workload, options, compare)
