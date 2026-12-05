"""Write the deterministic Phase 02 development workload."""

import csv
from pathlib import Path


WORKLOAD_PATH = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "workloads"
    / "phase-02-development.csv"
)
TOKEN_LENGTHS = ((128, 8), (256, 16), (512, 24), (768, 32))


def main() -> None:
    WORKLOAD_PATH.parent.mkdir(parents=True, exist_ok=True)
    with WORKLOAD_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("request_id", "arrival_seconds", "prompt_tokens", "output_tokens"))

        for index in range(1_000):
            group, position = divmod(index, 25)
            arrival_seconds = group + max(0, position - 19) * 0.02
            prompt_tokens, output_tokens = TOKEN_LENGTHS[index % len(TOKEN_LENGTHS)]
            writer.writerow((index + 1, f"{arrival_seconds:.2f}", prompt_tokens, output_tokens))


if __name__ == "__main__":
    main()
