"""Run a sample simulation using the standalone predictor."""

import argparse
from pathlib import Path

from .event_queue import EventQueue
from .kv_cache import KVCacheAllocator
from .predictor import RandomForestPredictor
from .replica_scheduler import ReplicaScheduler
from .request_generator import RequestGenerator
from .simulator import Simulator


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profiling-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data/profiling/a100/llama2-7b",
        help="Directory containing mlp.csv and attention.csv",
    )
    parser.add_argument(
        "--scenario",
        choices=tuple(RequestGenerator.request_mapping),
        default="single",
        help="Built-in workload to simulate (default: single)",
    )
    args = parser.parse_args()
    predictor = RandomForestPredictor(args.profiling_dir)
    cache = KVCacheAllocator(total_blocks=256, block_size=16)
    simulator = Simulator(RequestGenerator(args.scenario), EventQueue(), ReplicaScheduler(),
                          cache, predictor)
    simulator.run()
    metrics = simulator.get_metrics()
    request_metrics = {item.request_id: item for item in metrics.request_metrics}
    for request in simulator.completed_requests:
        timing = request_metrics[request.request_id]
        print(
            f"Request {request.request_id}: prompt={request.prompt_tokens}, "
            f"output={request.decode_generated}, arrived_at={request.arrived_at:.9f}s, "
            f"first_token_at={request.first_token_at:.9f}s, "
            f"completed_at={request.completed_at:.9f}s, "
            f"TTFT={timing.time_to_first_token:.9f}s, latency={timing.latency:.9f}s"
        )
    print(f"Completed {len(simulator.completed_requests)} request(s); "
          f"remaining KV-cache allocations: {len(cache.cached_tokens)}")
    if metrics.observation_interval_seconds is not None:
        print(f"Observation interval: {metrics.observation_interval_seconds:.9f}s")
    if metrics.request_throughput_per_second is None:
        print("Throughput: unavailable (empty or zero-duration workload)")
    else:
        print(f"Throughput: {metrics.request_throughput_per_second:.6f} requests/s, "
              f"{metrics.output_token_throughput_per_second:.6f} output tokens/s")
    for batch in simulator.batch_records:
        print(f"Batch {batch.start_time:.9f}s-{batch.end_time:.9f}s: "
              f"requests={batch.request_ids}, tokens={batch.scheduled_tokens}")


if __name__ == "__main__":
    main()
