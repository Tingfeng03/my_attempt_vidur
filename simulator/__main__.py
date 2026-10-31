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
    args = parser.parse_args()
    predictor = RandomForestPredictor(args.profiling_dir)
    cache = KVCacheAllocator(total_blocks=256, block_size=16)
    simulator = Simulator(RequestGenerator(), EventQueue(), ReplicaScheduler(), cache, predictor)
    simulator.run()
    for request in simulator.completed_requests:
        print(
            f"Request {request.request_id}: prompt={request.prompt_tokens}, "
            f"output={request.decode_generated}, completed_at={request.completed_at:.9f}s"
        )
    print(f"Completed {len(simulator.completed_requests)} request(s); "
          f"remaining KV-cache allocations: {len(cache.cached_tokens)}")


if __name__ == "__main__":
    main()
