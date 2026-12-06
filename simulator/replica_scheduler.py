"""Choose a bounded batch for one replica and reserve its KV cache."""

from collections import deque
from collections.abc import Sequence
from math import ceil

from .kv_cache import KVCacheAllocator
from .models import Batch, Request, RequestPhase, SchedulingDecision


class ReplicaScheduler:
    MAX_BATCH_SIZE = 128
    MAX_BATCH_TOKENS = 4096

    def decide(self, requests: Sequence[Request], kv_cache: KVCacheAllocator) -> SchedulingDecision:
        return SchedulingDecision(batch=self.select_batch(requests, kv_cache))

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


class VLLMReplicaScheduler(ReplicaScheduler):
    """Schedule full prefills and decodes in vLLM queue order."""

    def decide(self, requests: Sequence[Request], kv_cache: KVCacheAllocator) -> SchedulingDecision:
        preempted = []
        batch = self.select_batch(requests, kv_cache, preempted=preempted)
        return SchedulingDecision(batch=batch, preempted=tuple(preempted))

    def select_batch(
        self,
        requests: Sequence[Request],
        kv_cache: KVCacheAllocator,
        *,
        preempted: list[Request] | None = None,
    ) -> Batch | None:
        """Select a batch, allowing eviction when the caller collects the victims."""
        running = deque(request for request in requests if request.phase == RequestPhase.DECODE)
        prefill_slots = self.MAX_BATCH_SIZE - len(running)
        free_blocks = kv_cache.total_blocks - sum(
            ceil(tokens / kv_cache.block_size) for tokens in kv_cache.cached_tokens.values()
        )
        watermark = int(0.01 * kv_cache.total_blocks)
        prefills = []
        prefill_tokens = []
        token_budget = self.MAX_BATCH_TOKENS

        for request in requests:
            if request.phase not in (RequestPhase.WAITING, RequestPhase.PREFILL):
                continue
            tokens = request.prompt_tokens + request.decode_generated - request.prefill_processed
            cached = kv_cache.cached_tokens.get(request.request_id, 0)
            blocks = ceil((cached + tokens) / kv_cache.block_size) - ceil(cached / kv_cache.block_size)
            if (
                prefill_slots <= 0
                or not 0 < tokens <= token_budget
                or free_blocks - blocks < watermark
            ):
                break

            kv_cache.reserve(request, tokens)
            prefills.append(request)
            prefill_tokens.append(tokens)
            prefill_slots -= 1
            token_budget -= tokens
            free_blocks -= blocks

        if prefills:
            return Batch(requests=prefills, num_tokens=prefill_tokens)

        decodes = []
        decode_limit = min(self.MAX_BATCH_SIZE, self.MAX_BATCH_TOKENS)
        while running and len(decodes) < decode_limit:
            request = running.popleft()

            if free_blocks == 0:
                if preempted is None:
                    break
                # select the tail request to evict
                # evicts itself if only current request left
                victim = running.pop() if running else request
                free_blocks += ceil(kv_cache.cached_tokens[victim.request_id] / kv_cache.block_size)
                kv_cache.release(victim)
                preempted.append(victim)
                if victim is request:
                    break

            cached = kv_cache.cached_tokens.get(request.request_id, 0)
            kv_cache.reserve(request, 1)
            if cached % kv_cache.block_size == 0:
                free_blocks -= 1
            decodes.append(request)

        if not decodes:
            return None
        return Batch(requests=decodes, num_tokens=[1] * len(decodes))
