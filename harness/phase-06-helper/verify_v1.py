"""Verify V1 scheduling against the Phase 05 capture and an FCFS queue fixture."""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[2]
if __name__ == "__main__":
    sys.path.insert(0, str(REPO_ROOT))

from simulator.event_queue import EventQueue
from simulator.kv_cache import KVCacheAllocator
from simulator.models import EventType, V1Batch, V1Request
from simulator.replica_scheduler import V1Scheduler
from simulator.simulator import Simulator

CAPTURE_DIRECTORY = REPO_ROOT / ".venv" / "phase-05-modal" / "fcfs-smoke"
VLLM_COMMIT = "42172ad18fbc22c89d0063184e4570cc84186e16"


def load_reference(capture_directory: Path = CAPTURE_DIRECTORY) -> tuple[dict, list[dict]]:
    manifest_path = capture_directory / "manifest.json"
    decisions_path = capture_directory / "decisions.jsonl"

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        trace = decisions_path.read_text(encoding="utf-8")
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"Missing Phase 05 capture file {error.filename}. "
            "Restore the capture or recreate it using "
            "harness/build/phase-05-v1-fcfs-reference.md."
        ) from error

    decisions = [
        json.loads(line) for line in trace.splitlines() if line.strip()
    ]
    return manifest, decisions


class FixedDurationPredictor:
    def estimate_seconds(self, batch: V1Batch) -> float:
        return 1.0


def build_simulator(manifest: dict) -> Simulator:
    effective = manifest["effective"]
    kv_cache = KVCacheAllocator(
        total_blocks=effective["usable_kv_blocks"],
        block_size=effective["block_size"],
    )
    scheduler = V1Scheduler(
        max_num_seqs=effective["max_num_seqs"],
        max_num_batched_tokens=effective["max_num_batched_tokens"],
        kv_cache=kv_cache,
    )
    return Simulator(
        generator=None,
        events=EventQueue(),
        scheduler=scheduler,
        kv_cache=kv_cache,
        predictor=FixedDurationPredictor(),
    )


def snapshot(scheduler: V1Scheduler, reference_ids: list[str]) -> dict:
    cache = scheduler.kv_cache
    blocks = {
        request_id: (tokens + cache.block_size - 1) // cache.block_size
        for request_id, tokens in cache.cached_tokens.items()
    }
    return {
        "free_blocks": cache.total_blocks - sum(blocks.values()),
        "running": [reference_ids[r.request_id] for r in scheduler.running],
        "waiting": [reference_ids[r.request_id] for r in scheduler.waiting],
        "requests": {
            reference_ids[r.request_id]: {
                "status": r.status.name,
                "computed_tokens": r.num_computed_tokens,
                "output_tokens": r.num_output_tokens,
                "blocks": blocks.get(r.request_id, 0),
            }
            for r in (*scheduler.running, *scheduler.waiting)
        },
    }


def compare(expected: object, actual: object, path: str) -> None:
    """Report the first differing field, preserving list order."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        for key in expected:
            if key not in actual:
                raise ValueError(f"{path}.{key} mismatch\nExpected {expected[key]!r}\nActual   <missing>")
            compare(expected[key], actual[key], f"{path}.{key}")
        for key in actual.keys() - expected.keys():
            raise ValueError(f"{path}.{key} mismatch\nExpected <missing>\nActual   {actual[key]!r}")
    elif type(expected) is not type(actual) or expected != actual:
        raise ValueError(f"{path} mismatch\nExpected {expected!r}\nActual   {actual!r}")


def run_smoke() -> None:
    manifest, decisions = load_reference()
    compare(VLLM_COMMIT, manifest.get("vllm_commit"), "manifest.vllm_commit")
    effective = manifest["effective"]
    for field, expected in {
        "policy": "fcfs",
        "max_num_batched_tokens": 64,
        "max_num_seqs": 2,
        "block_size": 16,
        "usable_kv_blocks": 7521,
        "chunked_prefill": True,
        "prefix_caching": False,
        "speculative_decoding": False,
    }.items():
        compare(expected, effective.get(field), f"manifest.effective.{field}")
    compare([1, 2, 3, 4], [row["step"] for row in decisions], "Trace calls")

    simulator = build_simulator(manifest)
    scheduler = simulator.scheduler
    workload = manifest["workload"]
    reference_ids = list(workload)
    request_ids = {name: index for index, name in enumerate(reference_ids)}

    for decision in decisions:
        call = f"Call {decision['step']}"
        for name in decision["arrivals"]:
            request = V1Request(
                request_id=request_ids[name],
                arrived_at=simulator.now,
                prompt_tokens=workload[name]["prompt_tokens"],
                output_tokens=workload[name]["output_tokens"],
            )
            simulator.on_arrival(request)

        before = snapshot(scheduler, reference_ids)
        compare(decision["before_schedule"], before, f"{call} before_schedule")
        batch = simulator.schedule_next_batch().batch
        actual = []
        if batch is not None:
            actual = [
                [reference_ids[request.request_id], tokens]
                for request, tokens in zip(batch.requests, batch.num_tokens, strict=True)
            ]
        compare(decision["selected"], actual, f"{call} after_schedule.selected")
        compare(decision["after_schedule"], snapshot(scheduler, reference_ids), f"{call} after_schedule")

        completed_before = len(simulator.completed_requests)
        if batch is not None:
            if not simulator.events:
                raise ValueError(f"{call} after_schedule.completion_event mismatch\nExpected batch end\nActual   <missing>")
            event = simulator.events.pop()
            compare(EventType.BATCH_END, event.kind, f"{call} after_schedule.completion_event.kind")
            if event.batch is not batch:
                raise ValueError(f"{call} after_schedule.completion_event.batch mismatch\nExpected active batch\nActual   {event.batch!r}")
            simulator.now = event.time
            simulator.on_batch_end(event.batch)

        emitted = {}
        if batch is not None:
            for request in batch.requests:
                name = reference_ids[request.request_id]
                count = request.num_output_tokens - before["requests"][name]["output_tokens"]
                if count:
                    emitted[name] = count
        completed = {
            reference_ids[request.request_id]: request.num_output_tokens
            for request in simulator.completed_requests[completed_before:]
        }
        compare(decision["emitted"], emitted, f"{call} after_step.emitted")
        compare(decision["completed"], completed, f"{call} after_step.completed")
        compare(decision["after_step"], snapshot(scheduler, reference_ids), f"{call} after_step")
        print(f"{call} selections, emissions, completions, and state match", flush=True)

    completed_outputs = sorted(
        (reference_ids[request.request_id], request.num_output_tokens)
        for request in simulator.completed_requests
    )
    expected_outputs = sorted((name, spec["output_tokens"]) for name, spec in workload.items())
    compare(expected_outputs, completed_outputs, "Call 4 final.completed")
    compare(None, simulator.active_batch, "Call 4 final.active_batch")
    compare(False, bool(simulator.events), "Call 4 final.pending_events")
    compare(False, scheduler.has_unfinished_requests(), "Call 4 final.unfinished_requests")
    compare({}, simulator.kv_cache.cached_tokens, "Call 4 final.cached_tokens")


def run_queue() -> None:
    reference_ids = ["A", "B", "C"]
    requests = [
        V1Request(0, 0.0, 80, 2),
        V1Request(1, 0.25, 8, 1),
        V1Request(2, 0.50, 8, 1),
    ]
    cache = KVCacheAllocator(total_blocks=16, block_size=16)
    scheduler = V1Scheduler(max_num_seqs=1, max_num_batched_tokens=64, kv_cache=cache)
    generator = SimpleNamespace(generate=lambda: requests)

    # Each row describes the state after scheduling and before execution.
    expected_dispatches = [
        ("A", 64, [], []),
        ("A", 16, ["B", "C"], []),
        ("A", 1, ["B", "C"], []),
        ("B", 8, ["C"], ["A"]),
        ("C", 8, [], ["A", "B"]),
    ]

    class QueuePredictor(FixedDurationPredictor):
        def estimate_seconds(self, batch: V1Batch) -> float:
            index = len(simulator.batch_records)
            call = f"Call {index + 1} after_schedule"
            compare(True, index < len(expected_dispatches), f"{call}.expected_dispatch")
            name, tokens, waiting, completed = expected_dispatches[index]
            state = snapshot(scheduler, reference_ids)
            compare({
                "selected": [[name, tokens]],
                "running": [name],
                "waiting": waiting,
                "completed": completed,
            }, {
                "selected": [
                    [reference_ids[request.request_id], count]
                    for request, count in zip(batch.requests, batch.num_tokens, strict=True)
                ],
                "running": state["running"],
                "waiting": state["waiting"],
                "completed": [
                    reference_ids[request.request_id] for request in simulator.completed_requests
                ],
            }, call)
            return super().estimate_seconds(batch)

    simulator = Simulator(generator, EventQueue(), scheduler, cache, QueuePredictor())
    simulator.run()

    compare(5, len(simulator.batch_records), "Queue final.batch_count")
    for call, record in enumerate(simulator.batch_records, start=1):
        compare(float(call - 1), record.start_time, f"Call {call} batch.start_time")
        compare(float(call), record.end_time, f"Call {call} batch.end_time")
    compare(
        [("A", 2, 3.0), ("B", 1, 4.0), ("C", 1, 5.0)],
        [
            (reference_ids[r.request_id], r.num_output_tokens, r.completed_at)
            for r in simulator.completed_requests
        ],
        "Queue final.completions",
    )
    final = snapshot(scheduler, reference_ids)
    compare([], final["running"], "Queue final.running")
    compare([], final["waiting"], "Queue final.waiting")
    compare(16, final["free_blocks"], "Queue final.free_blocks")
    compare({}, cache.cached_tokens, "Queue final.cached_tokens")
    compare(None, simulator.active_batch, "Queue final.active_batch")
    compare(False, bool(simulator.events), "Queue final.pending_events")
    print("Queue check passed. Five FCFS batches completed and all 16 KV blocks recovered.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    checks = {"smoke": run_smoke, "queue": run_queue}
    parser.add_argument("--check", choices=checks, required=True)
    args = parser.parse_args()
    try:
        checks[args.check]()
    except (ValueError, FileNotFoundError, RuntimeError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
