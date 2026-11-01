"""Define the arrival workload."""

from collections.abc import Iterable

from .models import Request


class RequestGenerator:
    request_mapping = {
        "single": [(1, 0.0, 3, 2)],
        "simultaneous": [
            (9, 0.0, 3, 2),
            (1, 0.0, 4, 1),
        ],
        "staggered": [
            (1, 0.0, 3, 3),
            (2, 0.05, 4, 1),
            (3, 0.15, 2, 1),
        ],
    }

    def __init__(self, request_type: str = "single"):
        self.request_type = request_type

    def generate(self) -> Iterable[Request]:
        """Supply requests with arrival times and token lengths."""
        for id, arrival, prompt, output in self.request_mapping[self.request_type]:
            yield Request(
                request_id=id,
                arrived_at=arrival,
                prompt_tokens=prompt,
                output_tokens=output,
            )
        
