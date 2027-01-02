"""Check the V1 timing baseline against hand-worked batch inputs."""

import math
from pathlib import Path
import runpy
import sys
import unittest

from simulator.models import V1Batch, V1Request
from simulator.predictor import RandomForestPredictor
from test_predictor import RecordingModel


ROOT = Path(__file__).resolve().parents[1]
PROFILING = ROOT / "data/profiling/a100/llama2-7b"


def batch(*work):
    # The requests have already advanced by the time the predictor sees them.
    # Give each request an output target beyond its existing output history.
    return V1Batch(
        [V1Request(i, 0, prompt, output + 10, context + query, output)
         for i, (prompt, query, context, output) in enumerate(work)],
        [query for _, query, _, _ in work],
        tuple(context for _, _, context, _ in work),
        tuple(output for _, _, _, output in work),
    )


class V1FeaturesTest(unittest.TestCase):
    def setUp(self):
        self.predictor = RandomForestPredictor.__new__(RandomForestPredictor)
        self.predictor.models = {
            name: RecordingModel(1.0) for name in self.predictor.COMPUTE_OPERATIONS
        }
        self.predictor.models.update(attn_prefill=RecordingModel(2.0),
                                     attn_decode=RecordingModel(3.0))

    def check_features(self, work, compute, prefill=None, decode=None):
        inputs = self.predictor.v1_features(work)
        with self.subTest(work=work):
            for model in self.predictor.models.values():
                model.calls.clear()
            duration = self.predictor.estimate_v1_seconds(work)
            self.assertEqual(inputs.total_scheduled_tokens, sum(work.num_tokens))
            self.assertEqual([row.prior_context for row in inputs.requests],
                             list(work.computed_before))
            for name, model in self.predictor.models.items():
                features = {"num_tokens": compute}
                if name == "attn_prefill":
                    features = prefill
                if name == "attn_decode":
                    features = decode
                self.assertEqual(model.calls, [features] if features is not None else [])
                self.assertEqual(inputs.operator_inputs.get(name), features)
            expected_ms = 9 + 2 * (prefill is not None) + 3 * (decode is not None)
            self.assertAlmostEqual(duration, expected_ms * 32 / 1000)

    def test_prefill_uses_the_dispatch_context_even_for_a_one_token_tail(self):
        self.check_features(batch((65, 65, 0, 0)), 72,
                            dict(kv_cache_size=0, prefill_chunk_size_squared=65**2))
        self.check_features(batch((129, 65, 64, 0)), 72,
                            dict(kv_cache_size=64, prefill_chunk_size_squared=65**2))
        self.check_features(batch((65, 1, 64, 0)), 8,
                            dict(kv_cache_size=64, prefill_chunk_size_squared=1))

    def test_decode_counts_current_query_in_estimator_context(self):
        for context, rounded in ((63, 64), (64, 128)):
            self.check_features(batch((context, 1, context, 1)), 8,
                                decode=dict(batch_size=1, kv_cache_size=rounded))

    def test_mixed_aggregates_chunks_and_rounds_contexts_individually(self):
        self.check_features(
            batch((100, 3, 65, 0), (90, 4, 1, 0), (63, 1, 63, 1), (64, 1, 64, 1)), 16,
            prefill=dict(kv_cache_size=192, prefill_chunk_size_squared=25),
            decode=dict(batch_size=2, kv_cache_size=64),
        )

    def test_preserved_output_does_not_turn_catch_up_into_decode(self):
        # Includes recomputation beyond the prompt and a single-token catch-up.
        self.check_features(batch((32, 16, 32, 20)), 16,
                            dict(kv_cache_size=64, prefill_chunk_size_squared=256))
        self.check_features(batch((32, 1, 48, 20)), 8,
                            dict(kv_cache_size=64, prefill_chunk_size_squared=1))

    def test_invalid_snapshot_is_rejected(self):
        work = batch((32, 1, 32, 1))
        work.computed_before = ()
        with self.assertRaises(ValueError):
            self.predictor.v1_features(work)

    def test_real_baseline_returns_positive_finite_seconds(self):
        predictor = RandomForestPredictor(PROFILING)
        seconds = predictor.estimate_v1_seconds(batch((128, 64, 64, 0), (64, 1, 64, 1)))
        self.assertTrue(math.isfinite(seconds))
        self.assertGreater(seconds, 0)

    def test_optional_cache_save_uses_total_before_rounding(self):
        self.predictor.models["attn_kv_cache_save"] = RecordingModel(0.5)
        self.assertAlmostEqual(self.predictor.estimate_v1_seconds(batch((64, 1, 64, 1))),
                               0.4)
        self.assertEqual(self.predictor.models["attn_kv_cache_save"].calls, [{"num_tokens": 1}])


class ProfilingCoverageTest(unittest.TestCase):
    def test_prefill_boundaries_and_unseen_training_combination(self):
        helper = ROOT / "harness/phase-10-helper"
        original_path = sys.path[:]
        try:
            sys.path.insert(0, str(helper))
            audit = runpy.run_path(str(helper / "audit_v1.py"))
        finally:
            sys.path[:] = original_path
        coverage = audit["OperatorCoverage"](
            RandomForestPredictor.training_rows(PROFILING)["attn_prefill"]
        )
        for chunk, context, category, outside in (
            (48, 0, "outside_range", ["prefill_chunk_size_squared"]),
            (64, 0, "exact", []),
            (64, 4032, "exact", []),
            (113, 3968, "unseen_in_range", []),
            (113, 4096, "outside_range", ["kv_cache_size"]),
        ):
            with self.subTest(chunk=chunk, context=context):
                features = RandomForestPredictor.v1_features(
                    batch((chunk + context, chunk, context, 0))
                )
                self.assertEqual(coverage.classify(features.operator_inputs["attn_prefill"]),
                                 (category, outside))
