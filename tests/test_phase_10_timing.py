from copy import deepcopy
import gzip
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch


HELPER = Path(__file__).resolve().parents[1] / "harness/phase-10-helper"
collector = runpy.run_path(str(HELPER / "timed_workload.py"))
timed_workload = collector["time_workload"]
validation = SimpleNamespace(**runpy.run_path(str(HELPER / "timing_validation.py")))
capture_trace = runpy.run_path(
    str(HELPER.parent / "phase-08-helper/capture_v1.py"), run_name="phase08_capture",
)["capture_trace"]


class FakeEngine:
    def __init__(self):
        self.pending = {}
        self.call = 0
        self.forward = lambda: None
        pool = SimpleNamespace(get_num_free_blocks=lambda: 4)
        self.scheduler = SimpleNamespace(
            schedule=self.schedule, running=[], waiting=[], requests={},
            kv_cache_manager=SimpleNamespace(block_pool=pool),
        )

    def has_unfinished_requests(self):
        return bool(self.pending)

    def add_request(self, request_id, prompt, params):
        self.pending[request_id] = []

    def schedule(self):
        selected = {} if self.call == 2 else dict.fromkeys(self.pending, 1)
        return SimpleNamespace(num_scheduled_tokens=selected)

    def step(self):
        self.call += 1
        selected = self.scheduler.schedule().num_scheduled_tokens
        if selected:
            self.forward()
        outputs = []
        for request_id in selected:
            tokens = self.pending[request_id]
            tokens.append(100 + self.call)
            finished = len(tokens) == 2
            outputs.append(SimpleNamespace(request_id=request_id, finished=finished,
                                           outputs=[SimpleNamespace(token_ids=tokens)]))
            if finished:
                del self.pending[request_id]
        return outputs


class Phase10TimingTest(unittest.TestCase):
    def setUp(self):
        self.workload = [dict(request_id=key, prompt_tokens=1, prompt_token_ids=[1], output_tokens=2)
                         for key in (1, 2)]
        self.replay = {1: 1, 2: 1, 3: 0, 4: 0}

    def run_fake(self, *, collect=True, replay=None):
        engine = FakeEngine()
        original_schedule = engine.scheduler.schedule
        records, elapsed = timed_workload(engine, engine.scheduler, self.workload, SimpleNamespace,
                                          replay=self.replay if replay is None else replay,
                                          collect=collect)
        self.assertIs(engine.scheduler.schedule, original_schedule)
        self.assertFalse(engine.has_unfinished_requests())
        self.assertGreater(elapsed, 0)
        return records

    def test_replays_intake_while_busy_and_keeps_batchless_call(self):
        records = self.run_fake()
        self.assertEqual([row["arrivals"] for row in records], [["1"], ["2"], [], []])
        self.assertEqual([len(row["enqueue_offsets_seconds"]) for row in records], [1, 1, 0, 0])
        self.assertEqual(validation.replay_arrivals(self.workload, records), self.replay)
        self.assertEqual(validation.validate_completions(self.workload, records), 2)
        self.assertEqual(self.run_fake(collect=False), [])
        for record in records:
            record["step_wall_seconds"] = 0.010
        joined = validation.join_measurements(records, deepcopy(records),
                                              {1: 0.006, 3: 0.006, 4: 0.006})
        self.assertEqual([record["step"] for record in joined], [1, 2, 3, 4])
        self.assertIsNone(joined[1]["active_step_seconds"])
        self.assertIsNone(joined[1]["forward_seconds"])
        self.assertAlmostEqual(joined[2]["outside_forward_seconds"], 0.004)

    def test_wall_interval_excludes_intake_and_idle_wait(self):
        engine = FakeEngine()
        clock = SimpleNamespace(seconds=0)
        workload = [dict(self.workload[0], arrival_seconds=10)]
        add_request, step = engine.add_request, engine.step

        def advance(seconds):
            clock.seconds += seconds

        def slow_intake(*args):
            advance(2)
            return add_request(*args)

        def slow_step():
            advance(3)
            return step()

        engine.add_request = slow_intake
        engine.step = slow_step
        with patch.dict(timed_workload.__globals__,
                        perf_counter=lambda: clock.seconds, sleep=advance):
            records, elapsed = timed_workload(engine, engine.scheduler, workload, SimpleNamespace)

        self.assertEqual(records[0]["enqueue_offsets_seconds"], [12])
        self.assertEqual([record["step_wall_seconds"] for record in records], [3, 3, 3])
        self.assertEqual(elapsed, 21)

    def test_rejects_different_passes(self):
        records = self.run_fake()
        with self.assertRaisesRegex(ValueError, "Different call counts"):
            validation.validate_passes(records, records[:-1])
        for field, replacement in (
            ("step", 30), ("arrivals", ["9"]), ("selected", [["2", 1], ["1", 1]]),
            ("selected", [["1", 2], ["2", 1]]), ("emitted", {"2": 1}),
            ("emitted_token_ids", {"1": 999}), ("completed", {}),
        ):
            with self.subTest(field=field, replacement=replacement):
                changed = deepcopy(records)
                changed[2][field] = replacement
                with self.assertRaisesRegex(ValueError, f"Call 3:.*{field}"):
                    validation.validate_passes(records, changed)

    def test_rejects_arrival_order_and_misaligned_gpu_events(self):
        records = self.run_fake()
        with self.assertRaisesRegex(ValueError, "workload order"):
            validation.replay_arrivals(self.workload[::-1], records)
        with self.assertRaisesRegex(ValueError, r"missing calls \[3\], extra calls \[2\]"):
            validation.join_measurements(records, records, {1: 0.01, 2: 0.01, 4: 0.01})

    def test_rejects_short_replay(self):
        with self.assertRaisesRegex(RuntimeError, "exceeded 3 replay calls"):
            self.run_fake(replay={1: 1, 2: 1, 3: 0})

    def test_fixed_intake_can_continue_draining_after_the_last_arrival(self):
        engine = FakeEngine()
        records, _ = timed_workload(engine, engine.scheduler, self.workload, SimpleNamespace,
                                    intake_counts=[1, 1])
        self.assertEqual([row["arrivals"] for row in records], [["1"], ["2"], [], []])
        self.assertEqual(validation.validate_completions(self.workload, records), 2)

    def test_diagnostic_replays_the_real_trace_loop_and_attaches_events_to_calls(self):
        timing = self.run_fake()
        engine = FakeEngine()
        hooks = {}
        event_order = []

        def install(name, callback):
            hooks[name] = callback
            return SimpleNamespace(remove=lambda: hooks.pop(name))

        def forward():
            hooks["before"]()
            hooks["after"]()

        def event(*, enable_timing):
            self.assertTrue(enable_timing)

            def elapsed_time(end):
                self.assertEqual(event_order[-1], "synchronize")
                return 5.0

            return SimpleNamespace(record=lambda: event_order.append(engine.call),
                                   elapsed_time=elapsed_time)

        engine.forward = forward
        model = SimpleNamespace(register_forward_pre_hook=lambda hook: install("before", hook),
                                register_forward_hook=lambda hook: install("after", hook))
        cuda = SimpleNamespace(Event=event, synchronize=lambda: event_order.append("synchronize"))
        with patch.dict("sys.modules", {"vllm": SimpleNamespace(SamplingParams=SimpleNamespace)}):
            _, diagnostic, durations = collector["diagnostic_pass"](
                engine, engine.scheduler, model, self.workload, self.replay, capture_trace, cuda,
            )

        validation.validate_passes(timing, diagnostic)
        self.assertEqual(durations, {1: 0.005, 3: 0.005, 4: 0.005})
        self.assertEqual(event_order, [1, 1, 3, 3, 4, 4, "synchronize"])
        self.assertFalse(hooks)

    def test_overhead_uses_median_of_ratios_and_applies_limit(self):
        pairs = [dict(on_seconds=on, off_seconds=off) for on, off in [(2.04, 2), (1, 1), (48, 40)]]
        result = validation.summarize_overhead(pairs)
        self.assertAlmostEqual(result["median_slowdown"], 0.02)
        self.assertTrue(result["passed"])
        pairs[0]["on_seconds"] = 2.05
        self.assertFalse(validation.summarize_overhead(pairs)["passed"])

    def test_capture_manifest_records_the_workload_seed(self):
        engine = FakeEngine()
        engine.engine_core = SimpleNamespace(engine_core=SimpleNamespace(batch_queue=None))
        engine.scheduler.kv_cache_manager.block_pool.blocks = []

        def reset_prefix_cache():
            engine.call = 0
            return True

        engine.scheduler.reset_prefix_cache = reset_prefix_cache
        reference_manifest = dict(seed=8, effective=dict(usable_kv_blocks=4,
                                                         speculative_decoding=False,
                                                         async_scheduling=False))
        reference = dict(
            create_reference=lambda *_: (engine, engine.scheduler, SimpleNamespace(model=None),
                                         reference_manifest),
            workload_digest=lambda *_: "test-workload-digest",
            capture_trace=capture_trace,
        )
        workload = [dict(row, arrival_seconds=0) for row in self.workload]
        timing = SimpleNamespace(**collector)

        def replay_diagnostic(*args):
            records, _ = timed_workload(engine, engine.scheduler, workload, SimpleNamespace)
            return {}, records, {row["step"]: 0.001 for row in records if row["selected"]}

        timing.diagnostic_pass = replay_diagnostic
        app = SimpleNamespace(function=lambda **_: lambda func: func,
                              local_entrypoint=lambda: lambda func: func)
        modal = SimpleNamespace(App=lambda _: app, is_local=lambda: False,
                                Secret=SimpleNamespace(from_name=lambda _: None))
        modules = dict(modal=modal, torch=SimpleNamespace(cuda=None),
                       vllm=SimpleNamespace(SamplingParams=SimpleNamespace),
                       timed_workload=timing, timing_validation=validation)
        with patch.dict(sys.modules, modules), patch.object(sys, "path", sys.path.copy()):
            capture = runpy.run_path(str(HELPER / "capture_v1.py"))["capture_on_gpu"]
            with patch.object(runpy, "run_path", return_value=reference):
                payload = json.loads(gzip.decompress(capture("unrelated", workload, {"seed": 9})))

        self.assertEqual(payload["manifest"]["seed"], 9)
        self.assertEqual(payload["manifest"]["fixture"]["seed"], 9)
