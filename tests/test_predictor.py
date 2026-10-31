"""Check predictor feature extraction independently of model training."""

import math
import unittest

from simulator.models import Batch, Request, RequestPhase
from simulator.predictor import RandomForestPredictor


class RecordingModel:
    def __init__(self, value):
        self.value = value
        self.calls = []

    def predict(self, features):
        self.calls.append(features.iloc[0].to_dict())
        return [self.value]


class PredictorFeaturesTest(unittest.TestCase):
    def setUp(self):
        self.predictor = RandomForestPredictor.__new__(RandomForestPredictor)
        self.predictor.models = {
            name: RecordingModel(1.0)
            for name in RandomForestPredictor.COMPUTE_OPERATIONS
        }
        self.predictor.models["attn_prefill"] = RecordingModel(2.0)
        self.predictor.models["attn_decode"] = RecordingModel(3.0)

    def test_mixed_batch_features_and_seconds(self):
        prefill1 = Request(1, 0, 100, 2, RequestPhase.PREFILL, 65)
        prefill2 = Request(2, 0, 10, 2, RequestPhase.PREFILL, 0)
        decode1 = Request(3, 0, 63, 2, RequestPhase.DECODE, 63, 1)
        decode2 = Request(4, 0, 64, 2, RequestPhase.DECODE, 64, 1)
        batch = Batch([prefill1, prefill2, decode1, decode2], [3, 4, 1, 1])

        # 9 compute operations + prefill 2 + decode 3 ms, across 32 layers.
        self.assertAlmostEqual(self.predictor.estimate_seconds(batch), 0.448)
        self.assertEqual(
            self.predictor.models["attn_pre_proj"].calls[-1], {"num_tokens": 16}
        )
        self.assertEqual(
            self.predictor.models["attn_prefill"].calls[-1],
            {"kv_cache_size": 128, "prefill_chunk_size_squared": 25},
        )
        # Vidur truncates the mean 64.5 before rounding to granularity 64.
        self.assertEqual(
            self.predictor.models["attn_decode"].calls[-1],
            {"batch_size": 2, "kv_cache_size": 64},
        )

    def test_single_decode_context_rounds_above_boundary(self):
        request = Request(1, 0, 64, 2, RequestPhase.DECODE, 64, 1)
        self.predictor.estimate_seconds(Batch([request], [1]))
        self.assertEqual(
            self.predictor.models["attn_decode"].calls[-1],
            {"batch_size": 1, "kv_cache_size": 128},
        )
        self.assertEqual(self.predictor.models["attn_prefill"].calls, [])

    def test_optional_cache_save_uses_exact_tokens(self):
        self.predictor.models["attn_kv_cache_save"] = RecordingModel(0.5)
        request = Request(1, 0, 3, 2, RequestPhase.PREFILL)
        self.assertAlmostEqual(self.predictor.estimate_seconds(Batch([request], [3])), 0.368)
        self.assertEqual(
            self.predictor.models["attn_kv_cache_save"].calls[-1], {"num_tokens": 3}
        )

    def test_invalid_batch_and_duration_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "matching requests"):
            self.predictor.estimate_seconds(Batch([], []))
        self.predictor.models["attn_pre_proj"].value = math.nan
        request = Request(1, 0, 3, 2, RequestPhase.PREFILL)
        with self.assertRaisesRegex(ValueError, "invalid batch duration"):
            self.predictor.estimate_seconds(Batch([request], [3]))


if __name__ == "__main__":
    unittest.main()
