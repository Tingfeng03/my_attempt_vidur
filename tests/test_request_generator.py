"""Verify built-in workloads and independent request state."""

import unittest

from simulator.models import RequestPhase
from simulator.request_generator import RequestGenerator


class RequestGeneratorTest(unittest.TestCase):
    def test_default_workload_preserves_single_request(self):
        requests = list(RequestGenerator().generate())
        self.assertEqual(
            [(r.request_id, r.arrived_at, r.prompt_tokens, r.output_tokens)
             for r in requests],
            [(1, 0.0, 3, 2)],
        )

    def test_simultaneous_workload_preserves_values_and_input_order(self):
        requests = list(RequestGenerator("simultaneous").generate())
        self.assertEqual(
            [(r.request_id, r.arrived_at, r.prompt_tokens, r.output_tokens)
             for r in requests],
            [(9, 0.0, 3, 2), (1, 0.0, 4, 1)],
        )

    def test_repeated_generation_returns_fresh_request_state(self):
        generator = RequestGenerator("simultaneous")
        first = list(generator.generate())
        first[0].phase = RequestPhase.DECODE
        first[0].prefill_processed = first[0].prompt_tokens
        second = list(generator.generate())

        self.assertEqual(len(first), len(second))
        for original, fresh in zip(first, second):
            self.assertIsNot(original, fresh)
            self.assertEqual(fresh.phase, RequestPhase.WAITING)
            self.assertEqual(fresh.prefill_processed, 0)
            self.assertEqual(fresh.decode_generated, 0)
            self.assertIsNone(fresh.completed_at)

    def test_staggered_workload_values(self):
        requests = list(RequestGenerator("staggered").generate())
        self.assertEqual(
            [(r.request_id, r.arrived_at, r.prompt_tokens, r.output_tokens)
             for r in requests],
            [(1, 0.0, 3, 3), (2, 0.05, 4, 1), (3, 0.15, 2, 1)],
        )


if __name__ == "__main__":
    unittest.main()
