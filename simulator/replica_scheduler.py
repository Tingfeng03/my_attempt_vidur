"""Choose a bounded batch for one replica and reserve its KV cache."""

from collections import deque
from collections.abc import Sequence
from math import ceil

from .kv_cache import KVCacheAllocator, V1KVCacheAllocator
from .models import Batch, Request, RequestPhase, SchedulingDecision, V1Batch, V1Request, V1RequestPhase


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


class V1Scheduler:
    def __init__(self, max_num_seqs: int, max_num_batched_tokens: int, kv_cache: V1KVCacheAllocator, enable_prefix_caching: bool = True):
        self.max_num_seqs = max_num_seqs
        self.max_num_batched_tokens = max_num_batched_tokens
        self.waiting = deque()
        self.running = []
        self.kv_cache = kv_cache
        self.enable_prefix_caching = enable_prefix_caching

    def add_request(self, request: V1Request):
        self.waiting.append(request)

    def has_unfinished_requests(self) -> bool:
        return len(self.waiting) > 0 or len(self.running) > 0

    def schedule(self) -> V1Batch | None:
        """Schedule running requests, then admit waiters with the remaining budget."""
        remaining_budget = self.max_num_batched_tokens
        selected_requests = []
        scheduled_tokens = []
        computed_before = []
        output_before = []

        def assign(
            request: V1Request, 
            num_tokens: int, 
            cached_block_ids: tuple[int, ...] = (),
            reused_tokens: int = 0,
        ) -> None:
            nonlocal remaining_budget
            self.kv_cache.reserve(request, num_tokens, cached_block_ids)
            request.num_computed_tokens += reused_tokens  # reused tokens are not part of newly computed tokens
            selected_requests.append(request)
            scheduled_tokens.append(num_tokens)
            computed_before.append(request.num_computed_tokens)
            output_before.append(request.num_output_tokens)
            request.num_computed_tokens += num_tokens
            if self.enable_prefix_caching: # register the block into cache
                self.kv_cache.cache_full_blocks(request, computed_before[-1], request.num_computed_tokens)
            remaining_budget -= num_tokens

        preempt_any = False
        for request in self.running:
            if remaining_budget == 0:
                break

            num_tokens = min(request.num_new_tokens, remaining_budget)
            if num_tokens > 0:                
                preempt_current = False
                # retry allocation
                while not (self.kv_cache.can_reserve(request, num_tokens)):
                    victim_request = self.running.pop()
                    self._preempt(victim_request)
                    preempt_any = True
                    # stop trying if it reaches current request
                    if (victim_request is request):
                        preempt_current = True
                        break
                if not preempt_current:
                    assign(request, num_tokens)

        while (
            not preempt_any
            and self.waiting 
            and remaining_budget > 0 
            and len(self.running) < self.max_num_seqs
        ):
            cached_block_ids = []
            reused_tokens = 0
            request = self.waiting[0]

            if self.enable_prefix_caching:
                cached_block_ids, reused_tokens = self.kv_cache.get_computed_blocks(request)

            remaining_work = request.num_new_tokens - reused_tokens
            num_tokens = min(remaining_work, remaining_budget)
            if num_tokens <= 0 or not self.kv_cache.can_reserve(request, num_tokens, tuple(cached_block_ids)):
                break

            assign(request, num_tokens, cached_block_ids, reused_tokens)
            self.waiting.popleft()
            self.running.append(request)
            request.status = V1RequestPhase.RUNNING

        if not selected_requests:
            return None
        return V1Batch(
            requests=selected_requests,
            num_tokens=scheduled_tokens,
            computed_before=tuple(computed_before),
            output_before=tuple(output_before),
        )

    def on_batch_end(self, batch: V1Batch, request_to_output_tokens: dict[int, int] | None = None) -> list[V1Request]:
        completed_requests = []

        if self.enable_prefix_caching:
            for request, output_before in zip(batch.requests, batch.output_before, strict=True):
                will_emit = request.num_computed_tokens == (request.prompt_tokens + output_before)
                if will_emit and (
                    request_to_output_tokens is None
                    or request.request_id not in request_to_output_tokens
                ):
                    raise ValueError(f"Missing output token ID for request {request.request_id}")

        for request, output_before in zip(batch.requests, batch.output_before, strict=True):
            # decode tokens
            if request.num_computed_tokens == request.prompt_tokens +  output_before: 
                request.num_output_tokens += 1
                if (
                    request_to_output_tokens is not None 
                    and request.request_id in request_to_output_tokens
                    and len(request.output_token_ids) == output_before # important because output_token_ids is optional
                ):
                    request.output_token_ids.append(request_to_output_tokens[request.request_id])

            # check if the request has completed
            if request.num_output_tokens == request.output_tokens:
                request.status = V1RequestPhase.FINISHED
                self.running.remove(request)
                self.kv_cache.release(request)
                completed_requests.append(request)

        return completed_requests

    def _preempt(self, request: V1Request) -> None:
        self.kv_cache.release(request)
        request.num_computed_tokens = 0
        request.status = V1RequestPhase.PREEMPTED
        self.waiting.appendleft(request)