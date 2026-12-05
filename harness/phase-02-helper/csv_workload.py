"""Read a CSV workload for simulator verification."""

from collections.abc import Iterator
import csv
from pathlib import Path

from simulator.models import Request


class CsvWorkload:
    """Supply fresh requests in file order on every pass."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def generate(self) -> Iterator[Request]:
        expected_header = ["request_id", "arrival_seconds", "prompt_tokens", "output_tokens"]
        with self.path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != expected_header:
                raise ValueError(f"{self.path}: expected header {','.join(expected_header)}")

            for row in reader:
                if None in row:
                    raise ValueError(f"{self.path}:{reader.line_num}: too many columns")

                try:
                    request = Request(
                        request_id=int(row["request_id"]),
                        arrived_at=float(row["arrival_seconds"]),
                        prompt_tokens=int(row["prompt_tokens"]),
                        output_tokens=int(row["output_tokens"]),
                    )
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"{self.path}:{reader.line_num}: invalid request values") from exc
                yield request
