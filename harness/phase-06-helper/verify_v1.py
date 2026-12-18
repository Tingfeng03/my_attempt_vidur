"""Compare simulator scheduling decisions with the Phase 05 capture."""

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if __name__ == "__main__":
    sys.path.insert(0, str(REPO_ROOT))

from simulator.event_queue import EventQueue
from simulator.kv_cache import KVCacheAllocator
from simulator.models import Batch, Request
from simulator.replica_scheduler import VLLMReplicaScheduler
from simulator.simulator import Simulator

CAPTURE_DIRECTORY = REPO_ROOT / ".venv" / "phase-05-modal" / "fcfs-smoke"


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
    def estimate_seconds(self, batch: Batch) -> float:
        return 1.0


def build_simulator(manifest: dict) -> Simulator:
    effective = manifest["effective"]
    scheduler = VLLMReplicaScheduler()
    scheduler.MAX_BATCH_TOKENS = effective["max_num_batched_tokens"]
    scheduler.MAX_BATCH_SIZE = effective["max_num_seqs"]
    return Simulator(
        generator=None,
        events=EventQueue(),
        scheduler=scheduler,
        kv_cache=KVCacheAllocator(
            total_blocks=effective["usable_kv_blocks"],
            block_size=effective["block_size"],
        ),
        predictor=FixedDurationPredictor(),
    )


def run_smoke() -> None:
    manifest, decisions = load_reference()
    simulator = build_simulator(manifest)
    workload = manifest["workload"]
    reference_ids = list(workload)
    request_ids = {name: index for index, name in enumerate(reference_ids)}

    for decision in decisions:
        for name in decision["arrivals"]:
            request = Request(
                request_id=request_ids[name],
                arrived_at=simulator.now,
                prompt_tokens=workload[name]["prompt_tokens"],
                output_tokens=workload[name]["output_tokens"],
            )
            simulator.on_arrival(request)

        batch = simulator.schedule_next_batch().batch
        actual = []
        if batch is not None:
            actual = [
                [reference_ids[request.request_id], tokens]
                for request, tokens in zip(batch.requests, batch.num_tokens, strict=True)
            ]
        expected = decision["selected"]
        step = decision["step"]
        if actual != expected:
            raise ValueError(
                f"Call {step} mismatch in selected requests after scheduling\n"
                f"Expected {expected!r}\nActual   {actual!r}"
            )
        print(f"Call {step} selections match", flush=True)

        if batch is not None:
            event = simulator.events.pop()
            simulator.now = event.time
            simulator.on_batch_end(event.batch)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", choices=["smoke"], required=True)
    parser.parse_args()
    try:
        run_smoke()
    except (ValueError, FileNotFoundError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
