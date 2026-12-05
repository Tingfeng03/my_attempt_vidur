"""Verify the Phase 02 development workload with the bundled predictor."""

from collections import Counter
from math import ceil
from pathlib import Path
import sys
from time import perf_counter

# Direct execution starts with the helper directory on the import path.
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from csv_workload import CsvWorkload
from simulator.event_queue import EventQueue
from simulator.kv_cache import KVCacheAllocator
from simulator.models import Request
from simulator.predictor import RandomForestPredictor
from simulator.replica_scheduler import ReplicaScheduler
from simulator.simulator import Simulator


class ObservedKVCache(KVCacheAllocator):
    """Measure occupied blocks after each reservation."""

    peak_blocks = 0

    def reserve(self, request: Request, additional_tokens: int) -> None:
        super().reserve(request, additional_tokens)
        occupied_blocks = sum(
            ceil(tokens / self.block_size) for tokens in self.cached_tokens.values()
        )
        if occupied_blocks > self.total_blocks:
            raise RuntimeError(f"KV cache exceeded capacity at request {request.request_id}")
        self.peak_blocks = max(self.peak_blocks, occupied_blocks)


def main() -> None:
    started_at = perf_counter()
    workload_path = REPO_ROOT / "data" / "workloads" / "phase-02-development.csv"
    profiling_path = REPO_ROOT / "data" / "profiling" / "a100" / "llama2-7b"
    workload = CsvWorkload(workload_path)
    expected = list(workload.generate())
    expected_outputs = {request.request_id: request.output_tokens for request in expected}
    if len(expected) != 1_000 or len(expected_outputs) != len(expected):
        raise ValueError("The development CSV must contain 1,000 unique requests")
    if sum(expected_outputs.values()) != 20_000:
        raise ValueError("The development CSV must request 20,000 output tokens")

    scheduler = ReplicaScheduler()
    cache = ObservedKVCache(total_blocks=4096, block_size=16)
    predictor = RandomForestPredictor(profiling_path)
    simulator = Simulator(workload, EventQueue(), scheduler, cache, predictor)
    simulator.run()

    completed = simulator.completed_requests
    if Counter(request.request_id for request in completed) != Counter(expected_outputs.keys()):
        raise RuntimeError("Every submitted request must complete exactly once")
    for request in completed:
        if request.decode_generated != expected_outputs[request.request_id]:
            raise RuntimeError(f"Unexpected output count for request {request.request_id}")

    for batch in simulator.batch_records:
        if len(batch.request_ids) > scheduler.MAX_BATCH_SIZE:
            raise RuntimeError(f"Batch at {batch.start_time:.3f}s exceeded the request limit")
        if sum(batch.scheduled_tokens) > scheduler.MAX_BATCH_TOKENS:
            raise RuntimeError(f"Batch at {batch.start_time:.3f}s exceeded the token limit")

    first_batch = simulator.batch_records[0]
    initially_eligible = {
        request.request_id for request in expected if request.arrived_at <= first_batch.start_time
    }
    queued = initially_eligible.difference(first_batch.request_ids)
    if len(first_batch.request_ids) < 2 or not queued:
        raise RuntimeError("Expected the initial burst to exercise batching and queueing")
    if simulator.events or simulator.waiting or simulator.active_batch is not None:
        raise RuntimeError("Simulator still has pending work")
    if cache.cached_tokens:
        raise RuntimeError("Simulator still has request-owned KV blocks")

    metrics = simulator.get_metrics()
    wall_seconds = perf_counter() - started_at
    print(f"Workload: {workload_path}")
    print(f"Completed {metrics.request_count}/{len(expected)} requests exactly once")
    print(f"Generated {metrics.output_token_count} output tokens")
    print(f"Verified {len(simulator.batch_records)} batches against both limits")
    print(f"Initially queued requests: {len(queued)} of {len(initially_eligible)}")
    print(f"Peak KV blocks: {cache.peak_blocks}/{cache.total_blocks}; remaining: 0")
    print(f"Simulated duration: {metrics.observation_interval_seconds:.3f} s")
    print(f"Output throughput: {metrics.output_token_throughput_per_second:.2f} tokens/s")
    print(f"Local verification wall time: {wall_seconds:.2f} s")


if __name__ == "__main__":
    main()
