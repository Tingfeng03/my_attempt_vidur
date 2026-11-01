"""Choose a bounded batch for one replica and reserve its KV cache."""

from collections.abc import Sequence

from .kv_cache import KVCacheAllocator
from .models import Batch, Request, RequestPhase


class ReplicaScheduler:
    MAX_BATCH_SIZE = 128
    MAX_BATCH_TOKENS = 4096

    def select_batch(
        self, requests: Sequence[Request], kv_cache: KVCacheAllocator
    ) -> Batch | None:
        selected_requests = []
        selected_tokens = []
        total_tokens = 0

        for request in sorted(requests, key=lambda request: (request.arrived_at, request.input_order)):
            if len(selected_requests) >= self.MAX_BATCH_SIZE:
                break
            if request.phase in (RequestPhase.WAITING, RequestPhase.PREFILL):
                tokens = request.prompt_tokens - request.prefill_processed
            elif request.phase == RequestPhase.DECODE:
                tokens = 1
            else:
                continue

            if tokens <= 0 or total_tokens + tokens > self.MAX_BATCH_TOKENS:
                continue
            if not kv_cache.can_reserve(request, tokens):
                continue

            kv_cache.reserve(request, tokens)
            selected_requests.append(request)
            selected_tokens.append(tokens)
            total_tokens += tokens

        if not selected_requests:
            return None
        return Batch(requests=selected_requests, num_tokens=selected_tokens)
