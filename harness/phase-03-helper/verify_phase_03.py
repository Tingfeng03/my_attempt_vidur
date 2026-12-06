"""Verify the opt-in simulator policy against the saved Phase 03 captures."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import sys
from time import perf_counter

REPO_ROOT = Path(__file__).resolve().parents[2]
CAPTURE_ROOT = REPO_ROOT / ".venv" / "phase-03-modal"
WORKLOAD_ROOT = REPO_ROOT / "data" / "workloads"
PROFILES = REPO_ROOT / "data" / "profiling" / "a100" / "llama2-7b"
sys.path[:0] = [str(REPO_ROOT), str(REPO_ROOT / "harness" / "phase-02-helper")]

from csv_workload import CsvWorkload
from verify_phase_02_workload import ObservedKVCache
from simulator.event_queue import EventQueue
from simulator.kv_cache import KVCacheAllocator
from simulator.models import Batch, RequestPhase
from simulator.predictor import RandomForestPredictor
from simulator.replica_scheduler import VLLMReplicaScheduler
from simulator.simulator import Simulator


class FixedPredictor:
    """Advance the replay clock without using predicted or measured batch times."""

    def estimate_seconds(self, batch: Batch) -> float:
        return 1.0


def cache_snapshot(cache: KVCacheAllocator) -> dict:
    blocks = {
        str(request_id): ceil(tokens / cache.block_size)
        for request_id, tokens in cache.cached_tokens.items()
    }
    return {"blocks_by_request": blocks, "free_blocks": cache.total_blocks - sum(blocks.values())}


def compare_step(trace: Path, call: int, reference: dict, **actual) -> None:
    for field, value in actual.items():
        if field not in reference:
            raise ValueError(f"{trace}: scheduler call {call}, {field}: missing from capture")
        if value != reference[field]:
            raise ValueError(
                f"{trace}: scheduler call {call}, {field}: "
                f"vLLM {reference[field]!r}; simulator {value!r}"
            )


def verify_drain(sim: Simulator, expected: dict[str, int]) -> None:
    completed = Counter((str(request.request_id), request.decode_generated)
                        for request in sim.completed_requests)
    if completed != Counter(expected.items()):
        raise ValueError("Requests must complete exactly once with their declared output lengths")
    if sim.events or sim.waiting or sim.active_batch is not None or sim.kv_cache.cached_tokens:
        raise ValueError("The simulator did not drain its queues and release all KV blocks")


def replay_capture(capture: Path, workload: CsvWorkload, *, pressure: bool = False,
                   predictor=None) -> int:
    manifest_path = capture / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    digest = sha256(workload.path.read_bytes()).hexdigest()
    if (manifest["mode"], manifest["workload_hash_source"], manifest["workload_sha256"]) != (
        "reference", "csv", digest
    ):
        raise ValueError(f"{manifest_path}: reference capture does not match {workload.path}")

    capacity = manifest["starting_free_blocks"]
    block_size = manifest["engine_options"]["block_size"]
    if type(capacity) is not int or capacity <= 0 or block_size != 16:
        raise ValueError(f"{manifest_path}: expected positive capacity and 16-token blocks")

    pending = {}
    for order, request in enumerate(workload.generate()):
        request_id = str(request.request_id)
        if request_id in pending:
            raise ValueError(f"{workload.path}: duplicate request ID {request_id}")
        request.input_order = order
        pending[request_id] = request
    expected = {request_id: request.output_tokens for request_id, request in pending.items()}

    cache = KVCacheAllocator(capacity, block_size)
    sim = Simulator(workload, EventQueue(), VLLMReplicaScheduler(), cache,
                    FixedPredictor() if predictor is None else predictor)
    trace = capture / "decisions.jsonl"
    step = 0
    evicted = set()
    recomputed = set()
    with trace.open(encoding="utf-8") as records:
        for step, line in enumerate(records, start=1):
            try:
                reference = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{trace}: scheduler call {step}: {exc.msg}") from exc
            compare_step(trace, step, reference, step=step)
            for arrival in reference["arrivals"]:
                request_id = arrival["request_id"]
                if request_id not in pending:
                    raise ValueError(f"{trace}: scheduler call {step}, arrivals: unknown or duplicate ID {request_id!r}")
                sim.on_arrival(pending.pop(request_id))

            decision = sim.schedule_next_batch()
            batch = decision.batch
            victims = [str(request.request_id) for request in decision.preempted]
            selected = []
            if batch is not None:
                selected = [{"request_id": str(request.request_id), "scheduled_tokens": tokens}
                            for request, tokens in zip(batch.requests, batch.num_tokens)]
                recomputed.update(str(request.request_id) for request in batch.requests
                                  if request.phase == RequestPhase.PREFILL and request.decode_generated)
            evicted.update(victims)
            compare_step(trace, step, reference, selected=selected, preempted_ids=victims,
                         after_schedule=cache_snapshot(cache))

            completed_before = len(sim.completed_requests)
            if batch is not None:
                event = sim.events.pop()
                sim.now = event.time
                sim.on_batch_end(batch)
            completed = [{"request_id": str(request.request_id), "output_tokens": request.decode_generated}
                         for request in sim.completed_requests[completed_before:]]
            compare_step(trace, step, reference, after_step=cache_snapshot(cache), completed=completed)

    if not step or pending:
        raise ValueError(f"{trace}: incomplete arrival replay ({len(pending)} requests remain)")
    verify_drain(sim, expected)
    if pressure and not evicted.intersection(recomputed):
        raise ValueError(f"{trace}: pressure replay must exercise eviction followed by recomputation")
    print(f"{capture.name}: matched all {step} calls, completed {len(expected)} requests, "
          f"recovered {capacity} free blocks", flush=True)
    return capacity


def verify_predictor_run(workload: CsvWorkload, capacity: int) -> None:
    started = perf_counter()
    expected = {str(request.request_id): request.output_tokens for request in workload.generate()}
    if (len(expected), sum(expected.values())) != (1000, 20000):
        raise ValueError("The development CSV must contain 1,000 requests and 20,000 output tokens")

    scheduler = VLLMReplicaScheduler()
    cache = ObservedKVCache(capacity, 16)
    predictor = RandomForestPredictor(PROFILES)
    sim = Simulator(workload, EventQueue(), scheduler, cache, predictor)
    sim.run()
    verify_drain(sim, expected)
    for batch in sim.batch_records:
        if (len(batch.request_ids) > scheduler.MAX_BATCH_SIZE
                or sum(batch.scheduled_tokens) > scheduler.MAX_BATCH_TOKENS):
            raise ValueError(f"Batch at {batch.start_time:.3f}s exceeds a scheduling limit")

    metrics = sim.get_metrics()
    print(f"Predictor run: {metrics.request_count} requests, {metrics.output_token_count} output tokens, "
          f"{len(sim.batch_records)} batches, peak {cache.peak_blocks}/{capacity} blocks, "
          f"recovered {capacity} free blocks")
    print(f"Simulated duration {metrics.observation_interval_seconds:.3f}s; "
          f"local wall time {perf_counter() - started:.2f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development-capture", type=Path,
                        default=CAPTURE_ROOT / "reference-development-20261206")
    parser.add_argument("--pressure-capture", type=Path,
                        default=CAPTURE_ROOT / "reference-pressure-20261206")
    parser.add_argument("--development-csv", type=Path, default=WORKLOAD_ROOT / "phase-02-development.csv")
    parser.add_argument("--pressure-csv", type=Path, default=WORKLOAD_ROOT / "phase-03-kv-pressure.csv")
    args = parser.parse_args()

    try:
        development = CsvWorkload(args.development_csv)
        replay_capture(args.pressure_capture, CsvWorkload(args.pressure_csv), pressure=True)
        capacity = replay_capture(args.development_capture, development)
        verify_predictor_run(development, capacity)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Phase 03 verification failed: {exc}\n")


if __name__ == "__main__":
    main()
