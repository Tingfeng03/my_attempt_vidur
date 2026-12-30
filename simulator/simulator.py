"""Coordinate events for one replica and one active batch."""

import math

from collections.abc import Callable

from .event_queue import EventQueue
from .kv_cache import KVCacheAllocator, V1KVCacheAllocator
from .metrics import WorkloadMetrics, calculate_metrics
from .models import Batch, BatchRecord, Event, EventType, Request, RequestPhase, SchedulingDecision, V1Request, V1Batch
from .predictor import RandomForestPredictor
from .replica_scheduler import ReplicaScheduler, V1Scheduler
from .request_generator import RequestGenerator


class Simulator:
    def __init__(
        self,
        generator: RequestGenerator,
        events: EventQueue,
        scheduler: ReplicaScheduler | V1Scheduler,
        kv_cache: KVCacheAllocator | V1KVCacheAllocator,
        predictor: RandomForestPredictor,
        output_token_provider: Callable[[int, int], int] | None = None
    ) -> None:
        if kv_cache.block_size != 16:
            raise ValueError("This predictor requires a KV-cache block size of 16")
        self.generator = generator
        self.events = events
        self.scheduler = scheduler
        self.kv_cache = kv_cache
        self.predictor = predictor
        self.output_token_provider = output_token_provider
        self.now = 0.0
        self.waiting: list[Request] = []
        self.active_batch: Batch | V1Batch | None = None
        self.completed_requests: list[Request | V1Request] = []
        self.batch_records: list[BatchRecord] = []
        self._run_succeeded = False
        self._run_completed_start = 0

    def run(self) -> None:
        """Load arrivals and process events in time order."""
        self._run_succeeded = False
        self._run_completed_start = len(self.completed_requests)
        self.batch_records.clear()
        requests = list(self.generator.generate())
        seen_ids = set()
        # request validation
        for request in requests:
            if request.request_id in seen_ids:
                raise ValueError(f"Duplicate request ID: {request.request_id}")
            seen_ids.add(request.request_id)
            if (
                not isinstance(request.prompt_tokens, int)
                or isinstance(request.prompt_tokens, bool)
                or not isinstance(request.output_tokens, int)
                or isinstance(request.output_tokens, bool)
                or request.prompt_tokens <= 0
                or request.output_tokens <= 0
                or request.prompt_tokens + request.output_tokens > 4096
            ):
                raise ValueError(
                    f"Request {request.request_id} must have positive integer prompt and "
                    "output lengths totaling at most 4096 tokens"
                )
            if not math.isfinite(request.arrived_at) or request.arrived_at < 0:
                raise ValueError(f"Request {request.request_id} has an invalid arrival time")
            # check for impossible request
            if isinstance(self.scheduler, V1Scheduler):
                peak_KV_tokens_required = request.prompt_tokens + request.output_tokens - 1
                total_usable_capacity = self.kv_cache.total_blocks * self.kv_cache.block_size

                if (peak_KV_tokens_required > total_usable_capacity):
                    raise ValueError(
                        f"Request {request.request_id}, required tokens exceed available capacity \n "
                        f"Required Tokens: {peak_KV_tokens_required} \n"
                        f"Available Capacity: {total_usable_capacity}"
                    )

        for input_order, request in enumerate(requests):
            request.input_order = input_order
            self.events.push(Event(request.arrived_at, EventType.ARRIVAL, request=request))

        while self.events:
            curTimestamp = self.events.get_earliest_timestamp()
            self.now = curTimestamp

            while(self.events and self.events.get_earliest_timestamp() == curTimestamp):
                event = self.events.pop()
                if event.kind == EventType.ARRIVAL:
                    self.on_arrival(event.request)
                elif event.kind == EventType.BATCH_END:
                    self.on_batch_end(event.batch)

            if self.active_batch is None:
                decision = self.schedule_next_batch()
                while decision.batch is None and decision.preempted:
                    decision = self.schedule_next_batch()

        # check for unfinished request
        waiting_ids = []
        if isinstance(self.scheduler, V1Scheduler):
            if self.scheduler.has_unfinished_requests():
                waiting_ids += [request.request_id for request in self.scheduler.running] + [request.request_id for request in self.scheduler.waiting]

        else:
            if self.waiting:
                waiting_ids += [request.request_id for request in self.waiting]

        if waiting_ids or self.active_batch is not None:
            raise RuntimeError(
                f"Simulation stalled at time {self.now}: requests {waiting_ids} are "
                "still waiting or a batch has no completion event. Check KV-cache capacity."
            )
        self._run_succeeded = True

    def get_metrics(self) -> WorkloadMetrics:
        """Return metrics for the most recent successful run."""
        if not self._run_succeeded:
            raise RuntimeError("Metrics require a successful simulation run")
        return calculate_metrics(self.completed_requests[self._run_completed_start:])

    def on_arrival(self, request: Request | V1Request) -> None:
        if isinstance(self.scheduler, V1Scheduler):
            self.scheduler.add_request(request)
        else:
            self.waiting.append(request)

    def on_batch_end(self, batch: Batch | V1Batch) -> None:
        if self.active_batch is not batch:
            raise RuntimeError("Batch completion does not match the active batch")

        if isinstance(self.scheduler, V1Scheduler):
            self._complete_v1_batch(batch)
        else:
            self._complete_legacy_batch(batch)

        self.active_batch = None

    def _complete_v1_batch(self, batch: V1Batch) -> None:
        # construct request to output tokens mapping
        request_to_output_tokens = {}
        if self.scheduler.enable_prefix_caching:
            for request, output_before in zip(batch.requests, batch.output_before, strict=True):
                will_emit = request.num_computed_tokens == (request.prompt_tokens + output_before)
                if will_emit:
                    if self.output_token_provider is None:
                        raise ValueError("Output token provider is missing")
                    else:
                        token_id = self.output_token_provider(request.request_id, output_before)
                        request_to_output_tokens[request.request_id] = token_id

        completed_requests = self.scheduler.on_batch_end(batch, request_to_output_tokens)

        # record first token timing
        for request in batch.requests:
            if request.first_token_at is None and request.num_output_tokens > 0:
                request.first_token_at = self.now

        # record complete time
        for request in completed_requests:
            request.completed_at = self.now
            self.completed_requests.append(request)


    def _complete_legacy_batch(self, batch: Batch) -> None:
        for request, tokens in zip(batch.requests, batch.num_tokens):
            if request.phase == RequestPhase.PREFILL:
                request.prefill_processed += tokens
                if request.prefill_processed == request.prompt_tokens + request.decode_generated:
                    # The predictor tracks original prompt length and output history separately.
                    request.prefill_processed = request.prompt_tokens
                    if request.decode_generated == 0:
                        request.first_token_at = self.now
                    request.decode_generated += 1
                    request.phase = RequestPhase.DECODE

            elif request.phase == RequestPhase.DECODE:
                request.decode_generated += tokens

            if request.decode_generated == request.output_tokens:
                request.phase = RequestPhase.COMPLETE
                request.completed_at = self.now
                self.kv_cache.release(request)
                self.completed_requests.append(request)
            else:
                self.waiting.append(request)


    def schedule_next_batch(self) -> SchedulingDecision:
        if self.active_batch is not None:
            return SchedulingDecision()

        if isinstance(self.scheduler, V1Scheduler):
            decision = self._schedule_v1()
        else:
            decision = self._schedule_legacy()

        batch = decision.batch
        if batch is None:
            return decision

        duration = self.predictor.estimate_seconds(batch)
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError(f"Predictor returned invalid batch duration: {duration}")
        self.active_batch = batch
        end_time = self.now + duration
        self.events.push(Event(end_time, EventType.BATCH_END, batch=batch))
        self.batch_records.append(BatchRecord(
            start_time=self.now,
            end_time=end_time,
            request_ids=tuple(request.request_id for request in batch.requests),
            scheduled_tokens=tuple(batch.num_tokens),
        ))
        return decision

    def _schedule_v1(self) -> SchedulingDecision:
        batch = self.scheduler.schedule()

        return SchedulingDecision(batch)

    def _schedule_legacy(self) -> SchedulingDecision:
        decision = self.scheduler.decide(self.waiting, self.kv_cache)
        # vLLM prepends each victim in eviction order, reversing their waiting order.
        for request in decision.preempted:
            self.waiting.remove(request)
            request.phase = RequestPhase.WAITING
            request.prefill_processed = 0
            self.waiting.insert(0, request)

        if decision.batch is None:
            return decision

        for request in decision.batch.requests:
            self.waiting.remove(request)
            if request.phase == RequestPhase.WAITING:
                request.phase = RequestPhase.PREFILL

        return decision
