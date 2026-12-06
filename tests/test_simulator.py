"""Exercise token progress, cache lifecycle, and scheduler limits."""

import heapq
import math
import unittest

from simulator.event_queue import EventQueue
from simulator.kv_cache import KVCacheAllocator
from simulator.models import EventType, Request, RequestPhase
from simulator.replica_scheduler import ReplicaScheduler, VLLMReplicaScheduler
from simulator.request_generator import RequestGenerator
from simulator.simulator import Simulator


class ListGenerator:
    def __init__(self, requests):
        self.requests = requests

    def generate(self):
        yield from self.requests


class FixedPredictor:
    def __init__(self, cache, duration=0.1):
        self.cache = cache
        self.duration = duration
        self.batches = []

    def estimate_seconds(self, batch):
        self.batches.append((
            [(r.request_id, r.phase, r.prefill_processed, r.decode_generated)
             for r in batch.requests],
            list(batch.num_tokens),
            dict(self.cache.cached_tokens),
        ))
        return self.duration


def make_simulator(requests, blocks=256, duration=0.1):
    cache = KVCacheAllocator(total_blocks=blocks, block_size=16)
    predictor = FixedPredictor(cache, duration)
    simulator = Simulator(ListGenerator(requests), EventQueue(), ReplicaScheduler(), cache, predictor)
    return simulator, predictor, cache


class SimulatorTest(unittest.TestCase):
    def test_completion_and_arrival_tie_in_either_event_order(self):
        class TieOrderQueue:
            def __init__(self, first_kind):
                self.first_kind = first_kind
                self.entries = []
                self.counter = 0
                self.boundary_order = []

            def push(self, event):
                priority = 0 if event.kind == self.first_kind else 1
                heapq.heappush(self.entries, (event.time, priority, self.counter, event))
                self.counter += 1

            def pop(self):
                event = heapq.heappop(self.entries)[-1]
                if event.time == 0.1:
                    self.boundary_order.append(event.kind)
                return event

            def get_earliest_timestamp(self):
                return self.entries[0][0]

            def __bool__(self):
                return bool(self.entries)

        for first_kind in (EventType.ARRIVAL, EventType.BATCH_END):
            with self.subTest(first_kind=first_kind):
                queue = TieOrderQueue(first_kind)
                requests = [Request(9, 0, 16, 1), Request(1, 0.1, 16, 1)]
                cache = KVCacheAllocator(1, 16)
                simulator = Simulator(ListGenerator(requests), queue, ReplicaScheduler(),
                                      cache, FixedPredictor(cache))
                simulator.run()
                self.assertEqual(queue.boundary_order[0], first_kind)
                self.assertEqual([record.request_ids for record in simulator.batch_records],
                                 [(9,), (1,)])
                self.assertAlmostEqual(simulator.batch_records[1].start_time, 0.1)
                self.assertAlmostEqual(requests[1].completed_at, 0.2)
                self.assertEqual(cache.cached_tokens, {})

    def test_staggered_workload_replaces_completed_requests(self):
        cache = KVCacheAllocator(total_blocks=256, block_size=16)
        predictor = FixedPredictor(cache)
        simulator = Simulator(RequestGenerator("staggered"), EventQueue(),
                              ReplicaScheduler(), cache, predictor)
        simulator.run()

        self.assertEqual([[r[0] for r in batch[0]] for batch in predictor.batches],
                         [[1], [1, 2], [1, 3]])
        self.assertEqual([record.request_ids for record in simulator.batch_records],
                         [(1,), (1, 2), (1, 3)])
        self.assertEqual([record.scheduled_tokens for record in simulator.batch_records],
                         [(3,), (1, 4), (1, 2)])
        for record, start, end in zip(simulator.batch_records,
                                      [0.0, 0.1, 0.2], [0.1, 0.2, 0.3]):
            self.assertAlmostEqual(record.start_time, start)
            self.assertAlmostEqual(record.end_time, end)
        self.assertEqual({r.request_id for r in simulator.completed_requests}, {1, 2, 3})
        self.assertEqual(cache.cached_tokens, {})

        simulator.run()
        self.assertEqual(len(simulator.batch_records), 3)

    def test_builtin_generator_runs_in_simulator(self):
        cache = KVCacheAllocator(total_blocks=256, block_size=16)
        predictor = FixedPredictor(cache)
        simulator = Simulator(RequestGenerator("simultaneous"), EventQueue(),
                              ReplicaScheduler(), cache, predictor)
        simulator.run()
        self.assertEqual([r[0] for r in predictor.batches[0][0]], [9, 1])
        self.assertEqual({r.request_id for r in simulator.completed_requests}, {9, 1})
        self.assertEqual(cache.cached_tokens, {})

    def test_one_output_completes_at_prefill_and_releases_cache(self):
        request = Request(1, 0, 3, 1)
        simulator, predictor, cache = make_simulator([request])
        simulator.run()
        self.assertEqual(len(predictor.batches), 1)
        self.assertEqual(predictor.batches[0][1:], ([3], {1: 3}))
        self.assertEqual(request.decode_generated, 1)
        self.assertEqual(request.phase, RequestPhase.COMPLETE)
        self.assertAlmostEqual(request.completed_at, 0.1)
        self.assertEqual(simulator.completed_requests, [request])
        self.assertEqual(cache.cached_tokens, {})

    def test_two_outputs_use_one_decode_and_grow_cache(self):
        request = Request(1, 0, 3, 2)
        simulator, predictor, cache = make_simulator([request])
        simulator.run()
        self.assertEqual(len(predictor.batches), 2)
        self.assertEqual(predictor.batches[1][0], [(1, RequestPhase.DECODE, 3, 1)])
        self.assertEqual(predictor.batches[1][1:], ([1], {1: 4}))
        self.assertAlmostEqual(request.completed_at, 0.2)
        self.assertEqual(cache.cached_tokens, {})

    def test_simultaneous_requests_share_later_batches(self):
        requests = [Request(1, 0, 3, 2), Request(2, 0, 4, 2)]
        simulator, predictor, cache = make_simulator(requests)
        simulator.run()
        self.assertEqual([len(batch[0]) for batch in predictor.batches], [2, 2])
        self.assertEqual({r.request_id for r in simulator.completed_requests}, {1, 2})
        self.assertEqual(cache.cached_tokens, {})

    def test_simultaneous_requests_order(self):
        """Requests with equal arrival times follow input order, not ID order."""
        requests = [Request(9, 0, 3, 2), Request(1, 0, 4, 2)]
        simulator, predictor, cache = make_simulator(requests)
        simulator.run()
        first_batch_requests = predictor.batches[0][0]
        first_batch_ids = [snapshot[0] for snapshot in first_batch_requests]
        self.assertEqual(first_batch_ids, [9, 1])

    def test_arrival_time_precedes_input_order_for_returning_requests(self):
        requests = [Request(1, 0.05, 1, 1), Request(9, 0, 1, 2)]
        simulator, predictor, _ = make_simulator(requests)
        simulator.run()
        self.assertEqual([r[0] for r in predictor.batches[1][0]], [9, 1])

    def test_skipped_request_retains_priority_over_later_arrival(self):
        requests = [Request(9, 0, 16, 1), Request(2, 0, 16, 1),
                    Request(1, 0.05, 16, 1)]
        simulator, predictor, cache = make_simulator(requests, blocks=1)
        simulator.run()
        self.assertEqual([[r[0] for r in batch[0]] for batch in predictor.batches],
                         [[9], [2], [1]])
        self.assertEqual(cache.cached_tokens, {})

    def test_arrival_at_completion_can_use_released_cache(self):
        requests = [Request(9, 0, 16, 1), Request(1, 0.1, 16, 1)]
        simulator, predictor, cache = make_simulator(requests, blocks=1)
        simulator.run()
        self.assertEqual([[r[0] for r in batch[0]] for batch in predictor.batches],
                         [[9], [1]])
        self.assertAlmostEqual(requests[1].completed_at, 0.2)
        self.assertEqual(cache.cached_tokens, {})

    def test_completed_request_leaves_while_decode_and_arrival_share_batch(self):
        requests = [Request(1, 0, 3, 1), Request(2, 0, 4, 3),
                    Request(3, 0.05, 5, 1)]
        simulator, predictor, cache = make_simulator(requests, blocks=2)
        simulator.run()

        self.assertEqual([[r[0] for r in batch[0]] for batch in predictor.batches],
                         [[1, 2], [2, 3], [2]])
        self.assertEqual(predictor.batches[1][1:], ([1, 5], {2: 5, 3: 5}))
        self.assertEqual([request.decode_generated for request in requests], [1, 3, 1])
        for request, expected in zip(requests, [0.1, 0.3, 0.2]):
            self.assertAlmostEqual(request.completed_at, expected)
        self.assertEqual(cache.cached_tokens, {})

    def test_bad_requests_fail_before_any_cache_allocation(self):
        cases = [
            [Request(1, 0, 1, 1), Request(1, 0, 1, 1)],
            [Request(1, 0, 0, 1)],
            [Request(1, 0, 1, 0)],
            [Request(1, 0, 4096, 1)],
        ]
        for requests in cases:
            with self.subTest(requests=requests):
                simulator, _, cache = make_simulator(requests)
                with self.assertRaises(ValueError):
                    simulator.run()
                self.assertEqual(cache.cached_tokens, {})

    def test_exhausted_cache_reports_stall(self):
        simulator, _, _ = make_simulator([Request(1, 0, 16, 2)], blocks=1)
        with self.assertRaisesRegex(RuntimeError, "stalled"):
            simulator.run()

    def test_cache_growth_at_block_boundary_and_release(self):
        """ test cache boundary """
        cache = KVCacheAllocator(total_blocks=1, block_size=16)
        first = Request(1, 0, 15, 1)
        second = Request(2, 0, 16, 1)

        cache.reserve(first, 15)
        self.assertEqual(cache.cached_tokens, {1: 15})
        self.assertTrue(cache.can_reserve(first, 1))
        cache.reserve(first, 1)
        self.assertEqual(cache.cached_tokens, {1: 16})
        self.assertFalse(cache.can_reserve(first, 1))
        with self.assertRaises(ValueError):
            cache.reserve(first, 1)
        self.assertEqual(cache.cached_tokens, {1: 16})

        cache.release(first)
        self.assertEqual(cache.cached_tokens, {})
        self.assertTrue(cache.can_reserve(second, 16))
        cache.reserve(second, 16)
        self.assertEqual(cache.cached_tokens, {2: 16})

    def test_invalid_predictor_duration_is_rejected(self):
        simulator, _, _ = make_simulator([Request(1, 0, 3, 2)], duration=math.nan)
        with self.assertRaisesRegex(ValueError, "invalid batch duration"):
            simulator.run()
        self.assertEqual(simulator.batch_records, [])

    def test_request_batch_size_is_limited_before_reserving(self):
        requests = [Request(i, 0, 1, 2, RequestPhase.DECODE, 1, 1) for i in range(130)]
        cache = KVCacheAllocator(256, 16)
        batch = ReplicaScheduler().select_batch(requests, cache)
        self.assertEqual(len(batch.requests), 128)
        self.assertEqual(len(cache.cached_tokens), 128)

    def test_token_limit_skips_large_request_and_selects_smaller_one(self):
        requests = [
            Request(1, 0, 4095, 1),
            Request(2, 0, 2, 1),
            Request(3, 0, 1, 2, RequestPhase.DECODE, 1, 1),
        ]
        cache = KVCacheAllocator(512, 16)
        batch = ReplicaScheduler().select_batch(requests, cache)
        self.assertEqual([request.request_id for request in batch.requests], [1, 3])
        self.assertEqual(sum(batch.num_tokens), 4096)
        self.assertNotIn(2, cache.cached_tokens)


class VLLMReplicaSchedulerTest(unittest.TestCase):
    def test_prefill_stops_at_the_first_request_over_token_budget(self):
        prompts = [128, 256, 512, 768] * 3 + [128, 256]
        requests = [Request(i, 0, prompt, 8) for i, prompt in enumerate(prompts, start=1)]
        cache = KVCacheAllocator(7414, 16)

        batch = VLLMReplicaScheduler().select_batch(requests, cache)

        self.assertEqual([request.request_id for request in batch.requests], list(range(1, 11)))
        self.assertEqual(batch.num_tokens, prompts[:10])
        self.assertEqual(list(cache.cached_tokens), list(range(1, 11)))

    def test_admitted_prefill_defers_live_decode(self):
        requests = [Request(1, 0, 16, 3), Request(2, 0.05, 16, 1)]
        cache = KVCacheAllocator(256, 16)
        sim = Simulator(ListGenerator(requests), EventQueue(), VLLMReplicaScheduler(),
                        cache, FixedPredictor(cache))

        sim.run()

        self.assertEqual([batch.request_ids for batch in sim.batch_records], [(1,), (2,), (1,), (1,)])
        self.assertEqual(cache.cached_tokens, {})

    def test_live_decode_occupies_the_only_sequence_slot(self):
        running = Request(1, 0, 16, 2, RequestPhase.DECODE, 16, 1)
        waiting = Request(2, 0, 16, 1)
        cache = KVCacheAllocator(256, 16)
        cache.reserve(running, 16)
        scheduler = VLLMReplicaScheduler()
        scheduler.MAX_BATCH_SIZE = 1

        batch = scheduler.select_batch([running, waiting], cache)

        self.assertEqual(batch.requests, [running])
        self.assertEqual(batch.num_tokens, [1])
        self.assertNotIn(waiting.request_id, cache.cached_tokens)

    def test_prefill_stops_at_cache_watermark_and_falls_back_to_decode(self):
        running = Request(1, 0, 16, 2, RequestPhase.DECODE, 16, 1)
        waiting = [Request(2, 0, 1569, 1), Request(3, 0, 16, 1)]
        cache = KVCacheAllocator(100, 16)
        cache.reserve(running, 16)

        batch = VLLMReplicaScheduler().select_batch([running, *waiting], cache)

        self.assertEqual(batch.requests, [running])
        self.assertEqual(cache.cached_tokens, {1: 17})

    def test_decode_needs_a_free_block_even_when_its_tail_has_room(self):
        running = Request(1, 0, 15, 2, RequestPhase.DECODE, 15, 1)
        cache = KVCacheAllocator(1, 16)
        cache.reserve(running, 15)

        batch = VLLMReplicaScheduler().select_batch([running], cache)

        self.assertIsNone(batch)
        self.assertEqual(cache.cached_tokens, {1: 15})

    def test_preempted_decodes_requeue_in_reverse_eviction_order(self):
        running = [
            Request(i, 0, 16, 3, RequestPhase.DECODE, 16, 1, first_token_at=0.1)
            for i in range(1, 5)
        ]
        waiting = Request(5, 0.2, 16, 1)
        cache = KVCacheAllocator(4, 16)
        for request in running:
            cache.reserve(request, 16)
        sim = Simulator(ListGenerator([]), EventQueue(), VLLMReplicaScheduler(),
                        cache, FixedPredictor(cache))
        sim.waiting = [*running, waiting]

        decision = sim.schedule_next_batch()

        self.assertEqual(decision.batch.requests, running[:2])
        self.assertEqual(decision.preempted, (running[3], running[2]))
        self.assertEqual(sim.waiting, [running[2], running[3], waiting])
        self.assertEqual(cache.cached_tokens, {1: 17, 2: 17})
        for victim in decision.preempted:
            self.assertEqual((victim.phase, victim.prefill_processed), (RequestPhase.WAITING, 0))
            self.assertEqual((victim.decode_generated, victim.first_token_at), (1, 0.1))

    def test_self_preemption_retries_and_recompute_preserves_first_token(self):
        request = Request(1, 0, 15, 2)
        cache = KVCacheAllocator(1, 16)
        sim = Simulator(ListGenerator([request]), EventQueue(), VLLMReplicaScheduler(),
                        cache, FixedPredictor(cache))

        sim.run()

        self.assertEqual([batch.scheduled_tokens for batch in sim.batch_records], [(15,), (16,)])
        self.assertEqual(request.first_token_at, 0.1)
        self.assertEqual(request.decode_generated, 2)
        self.assertEqual(sim.completed_requests, [request])
        self.assertEqual(cache.cached_tokens, {})


if __name__ == "__main__":
    unittest.main()
