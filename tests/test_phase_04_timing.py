"""Check emission and timing math independently of the GPU runner."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "harness/phase-04-helper"))

from compare_timing import LIMITS, emissions, passes_timing, summarize, variation_failures


class Phase04TimingTests(unittest.TestCase):
    def test_cumulative_returns_across_an_interruption(self):
        steps = [
            (2, .001, .010, [("a", 1, False), ("b", 1, True)]),
            (2, .010, .012, [("a", 1, False)]),
            (2, .012, .014, []),
            (2, .014, .016, [("a", 2, False)]),
            (2, .016, .025, [("a", 3, True)]),
        ]
        tokens, completed = emissions(steps, {"a": 3, "b": 1})
        self.assertEqual(tokens, {"a": [.010, .016, .025], "b": [.010]})
        metrics = summarize({"a": 0, "b": 0}, tokens, completed)
        self.assertAlmostEqual(metrics["gap_median"], .0075)
        self.assertAlmostEqual(metrics["gap_p95"], .00885)
        self.assertAlmostEqual(metrics["output_tokens_per_second"], 160)

    def test_invalid_counts_and_incomplete_outputs(self):
        for invalid in (0, 3):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "cumulative"):
                emissions([(1, 0, 1, [("a", 1, False)]),
                           (1, 1, 2, [("a", invalid, False)])], {"a": 3})
        with self.assertRaisesRegex(ValueError, "complete every request"):
            emissions([(1, 0, 1, [("a", 1, False)])], {"a": 3})

    def test_metric_limits_include_the_boundary(self):
        self.assertTrue(passes_timing(LIMITS))
        self.assertTrue(passes_timing({k: -v for k, v in LIMITS.items()}))
        self.assertTrue(passes_timing({**LIMITS, "gap_p95": .7 / 1.0 - 1}))
        self.assertFalse(passes_timing({**LIMITS, "gap_p95": .301}))

    def test_tail_variability_blocks_freezing_even_with_stable_medians(self):
        stable = dict.fromkeys(LIMITS, 1.0)
        slow_tail = {**stable, "ttft_p95": 1.23}
        runs = [{"metrics": values} for values in (stable, slow_tail, stable)]
        self.assertEqual(variation_failures(runs), {"ttft_p95": [1.0, 1.23, 1.0]})
