"""Verify V1 scheduling, FCFS admission, and KV-block allocation."""

import argparse
import csv
from hashlib import sha256
import json
import sys
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[2]
if __name__ == "__main__":
    sys.path.insert(0, str(REPO_ROOT))

from simulator.event_queue import EventQueue
from simulator.kv_cache import V1KVCacheAllocator
from simulator.models import EventType, V1Batch, V1Request
from simulator.replica_scheduler import V1Scheduler
from simulator.simulator import Simulator

CAPTURE_DIRECTORY = REPO_ROOT / ".venv" / "phase-05-modal" / "fcfs-smoke"
PRESSURE_DIRECTORY = REPO_ROOT / ".venv" / "phase-07-modal" / "pressure"
DEVELOPMENT_DIRECTORY = REPO_ROOT / ".venv" / "phase-07-modal" / "development"
DEVELOPMENT_CSV = REPO_ROOT / "data" / "workloads" / "phase-02-development.csv"
VLLM_COMMIT = "42172ad18fbc22c89d0063184e4570cc84186e16"


def load_reference(capture_directory: Path = CAPTURE_DIRECTORY) -> tuple[dict, list[dict]]:
    manifest_path = capture_directory / "manifest.json"
    decisions_path = capture_directory / "decisions.jsonl"

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        trace = decisions_path.read_text(encoding="utf-8")
    except FileNotFoundError as error:
        plan = (
            "phase-07-v1-kv-cache-and-preemption.md"
            if capture_directory in (PRESSURE_DIRECTORY, DEVELOPMENT_DIRECTORY)
            else "phase-05-v1-fcfs-reference.md"
        )
        raise FileNotFoundError(
            f"Missing capture file {error.filename}. "
            f"Restore the capture or recreate it using harness/build/{plan}."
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
    kv_cache = V1KVCacheAllocator(
        total_blocks=effective["usable_kv_blocks"],
        block_size=effective["block_size"],
    )
    scheduler = V1Scheduler(
        max_num_seqs=effective["max_num_seqs"],
        max_num_batched_tokens=effective["max_num_batched_tokens"],
        kv_cache=kv_cache,
        enable_prefix_caching=False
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
    return {
        "free_blocks": cache.num_free_blocks,
        "running": [reference_ids[r.request_id] for r in scheduler.running],
        "waiting": [reference_ids[r.request_id] for r in scheduler.waiting],
        "requests": {
            reference_ids[r.request_id]: {
                "status": r.status.name,
                "computed_tokens": r.num_computed_tokens,
                "output_tokens": r.num_output_tokens,
                "blocks": len(cache.get_block_ids(r.request_id)),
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


def check_cache_drained(
    cache: V1KVCacheAllocator, reference_ids: list[str], boundary: str
) -> None:
    for request_id, name in enumerate(reference_ids):
        compare((), cache.get_block_ids(request_id), f"{boundary}.requests.{name}.block_ids")
    compare(cache.total_blocks, cache.num_free_blocks, f"{boundary}.free_blocks")
    free_ids = cache.get_free_block_ids()
    expected_ids = set(range(cache.total_blocks))
    compare(expected_ids, set(free_ids), f"{boundary}.free_block_ids")
    for block_id in range(cache.total_blocks):
        compare(0, cache.get_ref_count(block_id), f"{boundary}.ref_count[{block_id}]")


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
    replay_capture(manifest, decisions)


def run_pressure() -> None:
    manifest, decisions = load_reference(PRESSURE_DIRECTORY)
    compare("pressure", manifest.get("scenario"), "manifest.scenario")
    compare(VLLM_COMMIT, manifest.get("vllm_commit"), "manifest.vllm_commit")
    for field, expected in {
        "policy": "fcfs",
        "max_model_len": 32,
        "max_num_batched_tokens": 32,
        "max_num_seqs": 2,
        "block_size": 16,
        "num_gpu_blocks": 3,
        "usable_kv_blocks": 2,
        "chunked_prefill": True,
        "prefix_caching": False,
        "speculative_decoding": False,
    }.items():
        compare(expected, manifest["effective"].get(field), f"manifest.effective.{field}")
    compare({"a": {"prompt_tokens": 16, "output_tokens": 3},
             "b": {"prompt_tokens": 16, "output_tokens": 3}},
            manifest["workload"], "manifest.workload")
    compare([1, 2, 3, 4, 5], [row["step"] for row in decisions], "Trace calls")
    replay_capture(manifest, decisions, check_pressure=True)


def run_development() -> None:
    manifest, decisions = load_reference(DEVELOPMENT_DIRECTORY)
    compare("development", manifest.get("scenario"), "manifest.scenario")
    compare(VLLM_COMMIT, manifest.get("vllm_commit"), "manifest.vllm_commit")
    compare(sha256(DEVELOPMENT_CSV.read_bytes()).hexdigest(),
            manifest.get("workload_sha256"), "manifest.workload_sha256")
    with DEVELOPMENT_CSV.open(encoding="utf-8", newline="") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda row: float(row["arrival_seconds"]))
    workload = {
        row["request_id"]: {key: int(row[key]) for key in ("prompt_tokens", "output_tokens")}
        for row in rows
    }
    compare(1000, len(workload), "development.request_count")
    compare(workload, manifest["workload"], "manifest.workload")
    compare(list(workload), [name for row in decisions for name in row["arrivals"]],
            "development.arrival_order")
    compare(list(range(1, len(decisions) + 1)), [row["step"] for row in decisions],
            "development.scheduler_calls")
    effective = manifest["effective"]
    for field, expected in {
        "policy": "fcfs",
        "max_model_len": 4096,
        "max_num_batched_tokens": 2048,
        "max_num_seqs": 128,
        "block_size": 16,
        "chunked_prefill": True,
        "prefix_caching": False,
        "speculative_decoding": False,
    }.items():
        compare(expected, effective.get(field), f"manifest.effective.{field}")
    compare(True, 0 < effective["usable_kv_blocks"] <= effective["num_gpu_blocks"],
            "manifest.effective.valid_kv_capacity")
    replay_capture(manifest, decisions, check_pressure=True, verbose=False)
    print(f"Development matched {len(decisions)} calls and completed {len(workload)} requests. "
          f"All {effective['usable_kv_blocks']} KV blocks recovered.")


def compare_pressure(decision, before, after, selected, recompute_until, boundary):
    # Victims move from running to the front of waiting in reverse eviction order.
    preempted = [
        name for name in reversed(after["waiting"])
        if name in before["running"] and after["requests"][name]["status"] == "PREEMPTED"
    ]
    for name in preempted:
        computed = before["requests"][name]["computed_tokens"]
        recompute_until[name] = max(computed, recompute_until.get(name, 0))

    resumed = []
    recomputed = {}
    for name, tokens in selected:
        state = before["requests"][name]
        if state["status"] == "PREEMPTED":
            resumed.append(name)
        if name in recompute_until:
            start = state["computed_tokens"]
            end = min(start + tokens, recompute_until[name])
            if end > start:
                recomputed[name] = end - start
            if start + tokens >= recompute_until[name]:
                del recompute_until[name]

    compare(decision["preempted"], preempted, f"{boundary}.preempted")
    compare(decision["resumed"], resumed, f"{boundary}.resumed")
    compare(decision["recomputed_tokens"], recomputed, f"{boundary}.recomputed_tokens")


def replay_capture(
    manifest: dict, decisions: list[dict], *, check_pressure: bool = False, verbose: bool = True
) -> None:
    simulator = build_simulator(manifest)
    scheduler = simulator.scheduler
    workload = manifest["workload"]
    reference_ids = list(workload)
    request_ids = {name: index for index, name in enumerate(reference_ids)}
    recompute_until: dict[str, int] = {}
    first_token_times: dict[str, float] = {}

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
        after_schedule = snapshot(scheduler, reference_ids)
        compare(decision["after_schedule"], after_schedule, f"{call} after_schedule")
        if check_pressure:
            compare_pressure(decision, before, after_schedule, actual, recompute_until,
                             f"{call} after_schedule")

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
                    first_token_times.setdefault(name, simulator.now)
                if check_pressure:
                    compare(first_token_times.get(name), request.first_token_at,
                            f"{call} after_step.requests.{name}.first_token_at")
        completed = {
            reference_ids[request.request_id]: request.num_output_tokens
            for request in simulator.completed_requests[completed_before:]
        }
        compare(decision["emitted"], emitted, f"{call} after_step.emitted")
        compare(decision["completed"], completed, f"{call} after_step.completed")
        compare(decision["after_step"], snapshot(scheduler, reference_ids), f"{call} after_step")
        if verbose:
            print(f"{call} selections, emissions, completions, and state match", flush=True)

    completed_outputs = sorted(
        (reference_ids[request.request_id], request.num_output_tokens)
        for request in simulator.completed_requests
    )
    expected_outputs = sorted((name, spec["output_tokens"]) for name, spec in workload.items())
    final = f"Call {decisions[-1]['step']} final"
    compare(expected_outputs, completed_outputs, f"{final}.completed")
    compare(None, simulator.active_batch, f"{final}.active_batch")
    compare(False, bool(simulator.events), f"{final}.pending_events")
    compare(False, scheduler.has_unfinished_requests(), f"{final}.unfinished_requests")
    check_cache_drained(scheduler.kv_cache, reference_ids, final)


def run_queue() -> None:
    reference_ids = ["A", "B", "C"]
    requests = [
        V1Request(0, 0.0, 80, 2),
        V1Request(1, 0.25, 8, 1),
        V1Request(2, 0.50, 8, 1),
    ]
    cache = V1KVCacheAllocator(total_blocks=16, block_size=16)
    scheduler = V1Scheduler(max_num_seqs=1, max_num_batched_tokens=64, kv_cache=cache, enable_prefix_caching=False)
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
    check_cache_drained(cache, reference_ids, "Call 5 final")
    compare(None, simulator.active_batch, "Queue final.active_batch")
    compare(False, bool(simulator.events), "Queue final.pending_events")
    print("Queue check passed. Five FCFS batches completed and all 16 KV blocks recovered.")


def run_blocks() -> None:
    manifest_path = CAPTURE_DIRECTORY / "manifest.json"
    effective = json.loads(manifest_path.read_text(encoding="utf-8"))["effective"]
    total_blocks = effective["usable_kv_blocks"]
    block_size = effective["block_size"]
    compare(16, block_size, "Blocks setup.block_size")
    compare(7521, total_blocks, "Blocks setup.usable_kv_blocks")

    cache = V1KVCacheAllocator(total_blocks=total_blocks, block_size=block_size)
    request = V1Request(0, 0.0, 17, 1)
    next_request = V1Request(1, 0.0, 1, 1)
    initial = tuple(range(total_blocks))

    def check_pool(boundary: str, a: tuple[int, ...], b: tuple[int, ...],
                   free: tuple[int, ...]) -> None:
        compare(a, cache.get_block_ids(request.request_id), f"{boundary}.A.block_ids")
        compare(b, cache.get_block_ids(next_request.request_id), f"{boundary}.B.block_ids")
        compare(len(free), cache.num_free_blocks, f"{boundary}.free_count")
        actual = cache.get_free_block_ids()
        compare(len(free), len(actual), f"{boundary}.free_queue.length")
        for index, expected in enumerate(free):
            compare(expected, actual[index], f"{boundary}.free_queue[{index}]")
        owned = set(a + b)
        for block_id in initial:
            compare(int(block_id in owned), cache.get_ref_count(block_id),
                    f"{boundary}.ref_count[{block_id}]")

    check_pool("Call 0 initial", (), (), initial)
    for call, (scheduled, ids) in enumerate(((15, (0,)), (1, (0,)), (1, (0, 1))), start=1):
        before = request.num_computed_tokens
        cache.reserve(request, scheduled)
        compare(before, request.num_computed_tokens, f"Call {call} after_reserve.computed_tokens")
        request.num_computed_tokens += scheduled
        check_pool(f"Call {call} after_reserve", ids, (), initial[len(ids):])

    too_many_tokens = total_blocks * block_size
    compare(False, cache.can_reserve(request, too_many_tokens), "Call 4 before_reserve.can_reserve")
    check_pool("Call 4 before_reserve", (0, 1), (), initial[2:])
    rejected = False
    try:
        cache.reserve(request, too_many_tokens)
    except ValueError:
        rejected = True
    compare(True, rejected, "Call 4 after_reserve.rejected")
    check_pool("Call 4 after_reserve", (0, 1), (), initial[2:])

    cache.release(request)
    released = initial[2:] + (1, 0)
    check_pool("Call 5 after_release", (), (), released)
    cache.reserve(next_request, 1)
    check_pool("Call 6 after_reserve", (), (2,), released[1:])
    cache.release(next_request)
    check_pool("Call 7 after_release", (), (), released[1:] + (2,))
    print(f"Blocks check passed. Growth, rejection and release verified. All {total_blocks} blocks free.")


def run_phase_08(scenario: str, capture_dir: Path | None) -> None:
    helper = REPO_ROOT / "harness" / "phase-08-helper"
    sys.path.insert(0, str(helper))
    try:
        from replay_v1 import verify_pair

        verify_pair(capture_dir or REPO_ROOT / ".venv" / "phase-08-modal" / scenario,
                    scenario, compare)
    finally:
        sys.path.remove(str(helper))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    checks = {
        "smoke": run_smoke,
        "queue": run_queue,
        "blocks": run_blocks,
        "pressure": run_pressure,
        "development": run_development,
    }
    phase_09 = {
        "prefix-pressure": ("shared-release", "surviving-hits", "generated-hits", "evicted-hits", "repeated"),
        "prefix-development": ("unrelated", "shared-system", "long-prefix"),
        "prefix-stress": (),
    }
    parser.add_argument("--check", choices=(*checks, "prefix", "sharing", *phase_09), required=True)
    parser.add_argument("--capture-dir", type=Path, help="Override the capture root")
    parser.add_argument("--fixture", choices=tuple(name for names in phase_09.values() for name in names))
    args = parser.parse_args()
    if args.capture_dir is not None and args.check in checks:
        parser.error("--capture-dir applies to prefix, sharing and Phase 09 checks")
    if args.fixture and args.fixture not in phase_09.get(args.check, ()):
        parser.error(f"--fixture {args.fixture} cannot be used with {args.check}")
    try:
        if args.check in checks:
            checks[args.check]()
        elif args.check in phase_09:
            sys.path[:0] = [str(REPO_ROOT / "harness" / f"phase-{phase}-helper") for phase in ("08", "09")]
            try:
                if args.check == "prefix-pressure":
                    from verify_pressure import verify_pressure as verify
                elif args.check == "prefix-development":
                    from verify_development import verify_development as verify
                else:
                    from verify_stress import verify_stress as verify

                verify(args.capture_dir or REPO_ROOT / ".venv" / "phase-09-modal" / args.check,
                       args.fixture, compare)
            finally:
                del sys.path[:2]
        else:
            run_phase_08(args.check, args.capture_dir)
    except (ValueError, FileNotFoundError, RuntimeError, KeyError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
