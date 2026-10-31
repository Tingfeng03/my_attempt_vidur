"""Define the arrival workload."""

from collections.abc import Iterable

from .models import Request


class RequestGenerator:
    def generate(self) -> Iterable[Request]:
        """Supply requests with arrival times and token lengths."""
        yield Request(
            request_id=1,
            arrived_at=0.0,
            prompt_tokens=3,
            output_tokens=2,
        )
        
