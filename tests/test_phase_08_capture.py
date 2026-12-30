import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch


COLLECTOR_PATH = Path(__file__).resolve().parents[1] / "harness/phase-08-helper/capture_v1.py"
spec = importlib.util.spec_from_file_location("phase_08_capture_v1", COLLECTOR_PATH)
collector = importlib.util.module_from_spec(spec)
spec.loader.exec_module(collector)

REPLAY_PATH = COLLECTOR_PATH.with_name("replay_v1.py")
spec = importlib.util.spec_from_file_location("phase_08_replay_v1", REPLAY_PATH)
replayer = importlib.util.module_from_spec(spec)
with patch.dict(sys.modules, {"capture_v1": collector}):
    spec.loader.exec_module(replayer)

VERIFY_PATH = COLLECTOR_PATH.parents[1] / "phase-06-helper/verify_v1.py"
spec = importlib.util.spec_from_file_location("phase_08_verification_cli", VERIFY_PATH)
verification = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verification)


class FakeEngine:
    def __init__(self, output_history):
        self.output_history = iter(output_history)
        self.finished = False
        self.submitted = []
        self.scheduler = SimpleNamespace(
            kv_cache_manager=SimpleNamespace(
                block_pool=SimpleNamespace(get_num_free_blocks=lambda: 4),
            ),
            requests={}, running=[], waiting=[],
            schedule=lambda: SimpleNamespace(num_scheduled_tokens={"7": 1}),
        )

    def has_unfinished_requests(self):
        return bool(self.submitted) and not self.finished

    def add_request(self, request_id, prompt, sampling_params):
        self.submitted.append((request_id, prompt, sampling_params.max_tokens))

    def step(self):
        self.scheduler.schedule()
        token_ids, self.finished = next(self.output_history)
        return [SimpleNamespace(
            request_id="7",
            outputs=[SimpleNamespace(token_ids=token_ids)],
            finished=self.finished,
        )]


class Phase08CaptureTest(unittest.TestCase):
    workload = [{
        "request_id": 7, "arrival_seconds": 0.0, "prompt_tokens": 2,
        "output_tokens": 2, "prompt_token_ids": (19, 31),
    }]

    def capture(self, engine):
        with patch.dict("sys.modules", {"vllm": SimpleNamespace(SamplingParams=SimpleNamespace)}):
            return collector.capture_trace(engine, engine.scheduler, self.workload)

    def test_captures_exact_prompt_and_only_new_output_token_ids(self):
        engine = FakeEngine([((), False), ((0,), False), ((0, 902), True)])

        initial, records = self.capture(engine)

        self.assertEqual(engine.submitted, [("7", {"prompt_token_ids": [19, 31]}, 2)])
        self.assertEqual([row["arrivals"] for row in records], [["7"], [], []])
        self.assertEqual([row["emitted"] for row in records], [{}, {"7": 1}, {"7": 1}])
        self.assertEqual([row["emitted_token_ids"] for row in records], [{}, {"7": 0}, {"7": 902}])
        self.assertEqual(records[-1]["completed"], {"7": 2})
        self.assertEqual(records[-1]["after_step"], initial)

    def test_rejects_multiple_emissions_and_restores_schedule(self):
        engine = FakeEngine([((901, 902), True)])
        original_schedule = engine.scheduler.schedule

        with self.assertRaisesRegex(RuntimeError, "Unexpected output increment for 7: 2"):
            self.capture(engine)

        self.assertIs(engine.scheduler.schedule, original_schedule)


class Phase08ReplayTest(unittest.TestCase):
    def test_replay_normalizes_block_ids_and_reports_first_difference(self):
        initial = dict(free_blocks=2, free_order=[10, 14], running=[], waiting=[], requests={})
        before = dict(initial, waiting=["0"], requests={
            "0": dict(status="WAITING", computed_tokens=0, output_tokens=0, block_ids=[[]]),
        })
        scheduled = dict(free_blocks=1, free_order=[14], running=["0"], waiting=[], requests={
            "0": dict(status="RUNNING", computed_tokens=1, output_tokens=0, block_ids=[[10]]),
        })
        record = dict(step=1, arrivals=["0"], selected=[["0", 1]],
                      before_schedule=before, after_schedule=scheduled,
                      emitted={"0": 1}, emitted_token_ids={"0": 0}, completed={"0": 1},
                      after_step=dict(initial, free_order=[14, 10]))
        manifest = dict(initial=initial, effective=dict(usable_kv_blocks=2, block_size=16,
                        max_num_seqs=1, max_num_batched_tokens=16, prefix_caching=True),
                        workload=[dict(request_id=0, arrival_seconds=0.0, prompt_tokens=1,
                                       output_tokens=1, prompt_token_ids=[19])])

        self.assertEqual(replayer.replay(manifest, [record], verification.compare), {"0": 0})

        scheduled["requests"]["0"]["computed_tokens"] = 2
        with self.assertRaisesRegex(
            ValueError,
            r"Call 1 after_schedule\.requests\.0\.computed_tokens mismatch\s+Expected 2\s+Actual\s+1",
        ):
            replayer.replay(manifest, [record], verification.compare)
