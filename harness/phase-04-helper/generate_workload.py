"""Generate the frozen Phase 04 mixed-load workload."""

import argparse
import csv
from hashlib import sha256
from pathlib import Path
import random

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "data/workloads/phase-04-held-out.csv"
PROMPTS = (96, 192, 320, 448, 640, 896, 1024)
OUTPUTS = (1, 7, 13, 21, 29, 41)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--seed", type=int, default=404)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    offsets_ms = [cycle * 2000 + offset for cycle in range(20)
                  for offset in [*range(0, 70, 2), *range(600, 1800, 80)]]
    with args.output.open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target, lineterminator="\n")
        writer.writerow(("request_id", "arrival_seconds", "prompt_tokens", "output_tokens"))
        for request_id, offset in enumerate(offsets_ms, start=1):
            writer.writerow((request_id, f"{offset / 1000:.3f}", rng.choice(PROMPTS),
                             rng.choice(OUTPUTS)))
    print(f"{args.output} SHA-256 {sha256(args.output.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
