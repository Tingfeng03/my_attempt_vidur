"""Verify metrics against deterministic simulated and edge-case workloads."""

import unittest

from simulator.event_queue import EventQueue
from simulator.kv_cache import KVCacheAllocator
from simulator.metrics import calculate_metrics
from simulator.models import Request, RequestPhase
from simulator.replica_scheduler import ReplicaScheduler
from simulator.request_generator import RequestGenerator
from simulator.simulator import Simulator


class ListGenerator:
    def generate(self):
        yield Request(1, 0.0, 3, 2)
        yield Request(2, 0.05, 4, 1)


class FixedPredictor:
    def estimate_seconds(self, batch):
        return 0.1


class MetricsTest(unittest.TestCase):
    def test_staggered_experiment_exposes_timestamps_metrics_and_batches(self):
        simulator = Simulator(RequestGenerator("staggered"), EventQueue(),
                              ReplicaScheduler(), KVCacheAllocator(256, 16),
                              FixedPredictor())
        simulator.run()

        requests = {request.request_id: request for request in simulator.completed_requests}
        metrics = simulator.get_metrics()
        per_request = {item.request_id: item for item in metrics.request_metrics}
        for request_id, first, completed, ttft, latency in [
            (1, 0.1, 0.3, 0.1, 0.3),
            (2, 0.2, 0.2, 0.15, 0.15),
            (3, 0.3, 0.3, 0.15, 0.15),
        ]:
            with self.subTest(request_id=request_id):
                self.assertAlmostEqual(requests[request_id].first_token_at, first)
                self.assertAlmostEqual(requests[request_id].completed_at, completed)
                self.assertAlmostEqual(per_request[request_id].time_to_first_token, ttft)
                self.assertAlmostEqual(per_request[request_id].latency, latency)
        self.assertEqual(metrics.request_count, 3)
        self.assertEqual(metrics.output_token_count, 5)
        self.assertAlmostEqual(metrics.request_throughput_per_second, 10)
        self.assertAlmostEqual(metrics.output_token_throughput_per_second, 5 / 0.3)
        self.assertEqual([record.request_ids for record in simulator.batch_records],
                         [(1,), (1, 2), (1, 3)])
        self.assertEqual([record.scheduled_tokens for record in simulator.batch_records],
                         [(3,), (1, 4), (1, 2)])

    def test_simulated_request_and_workload_metrics(self):
        simulator = Simulator(ListGenerator(), EventQueue(), ReplicaScheduler(),
                              KVCacheAllocator(256, 16), FixedPredictor())
        simulator.run()
        metrics = simulator.get_metrics()
        per_request = {item.request_id: item for item in metrics.request_metrics}

        self.assertAlmostEqual(per_request[1].time_to_first_token, 0.1)
        self.assertAlmostEqual(per_request[1].latency, 0.2)
        self.assertAlmostEqual(per_request[2].time_to_first_token, 0.15)
        self.assertAlmostEqual(per_request[2].latency, 0.15)
        self.assertEqual(metrics.request_count, 2)
        self.assertEqual(metrics.output_token_count, 3)
        self.assertAlmostEqual(metrics.observation_interval_seconds, 0.2)
        self.assertAlmostEqual(metrics.request_throughput_per_second, 10)
        self.assertAlmostEqual(metrics.output_token_throughput_per_second, 15)

    def test_empty_workload_has_no_interval_or_rates(self):
        metrics = calculate_metrics([])
        self.assertEqual(metrics.request_metrics, [])
        self.assertEqual(metrics.request_count, 0)
        self.assertEqual(metrics.output_token_count, 0)
        self.assertIsNone(metrics.observation_interval_seconds)
        self.assertIsNone(metrics.request_throughput_per_second)
        self.assertIsNone(metrics.output_token_throughput_per_second)

    def test_simulator_metrics_reject_before_run_and_after_stall(self):
        class StallingGenerator:
            def generate(self):
                yield Request(1, 0, 16, 2)

        simulator = Simulator(StallingGenerator(), EventQueue(), ReplicaScheduler(),
                              KVCacheAllocator(1, 16), FixedPredictor())
        with self.assertRaisesRegex(RuntimeError, "successful"):
            simulator.get_metrics()
        with self.assertRaisesRegex(RuntimeError, "stalled"):
            simulator.run()
        with self.assertRaisesRegex(RuntimeError, "successful"):
            simulator.get_metrics()

    def test_empty_successful_simulation_returns_empty_metrics(self):
        class EmptyGenerator:
            def generate(self):
                return iter(())

        simulator = Simulator(EmptyGenerator(), EventQueue(), ReplicaScheduler(),
                              KVCacheAllocator(1, 16), FixedPredictor())
        simulator.run()
        metrics = simulator.get_metrics()
        self.assertEqual(metrics.request_count, 0)
        self.assertIsNone(metrics.observation_interval_seconds)
        self.assertIsNone(metrics.request_throughput_per_second)

    def test_metrics_cover_only_the_most_recent_successful_run(self):
        simulator = Simulator(ListGenerator(), EventQueue(), ReplicaScheduler(),
                              KVCacheAllocator(256, 16), FixedPredictor())
        simulator.run()
        simulator.run()
        metrics = simulator.get_metrics()
        self.assertEqual(metrics.request_count, 2)
        self.assertEqual(metrics.output_token_count, 3)
        self.assertAlmostEqual(metrics.observation_interval_seconds, 0.2)

    def test_zero_interval_has_no_rates(self):
        request = Request(1, 0, 1, 1, phase=RequestPhase.COMPLETE,
                          decode_generated=1, first_token_at=0, completed_at=0)
        metrics = calculate_metrics([request])
        self.assertEqual(metrics.observation_interval_seconds, 0)
        self.assertIsNone(metrics.request_throughput_per_second)
        self.assertIsNone(metrics.output_token_throughput_per_second)

    def test_incomplete_and_invalid_timestamps_are_rejected(self):
        cases = [
            Request(1, 0, 1, 1),
            Request(1, 0, 1, 1, phase=RequestPhase.COMPLETE,
                    decode_generated=1, first_token_at=0.2, completed_at=0.1),
            Request(1, 0, 1, 1, phase=RequestPhase.COMPLETE,
                    decode_generated=1, first_token_at=float("nan"), completed_at=0.1),
        ]
        for request in cases:
            with self.subTest(request=request), self.assertRaises(ValueError):
                calculate_metrics([request])


if __name__ == "__main__":
    unittest.main()
