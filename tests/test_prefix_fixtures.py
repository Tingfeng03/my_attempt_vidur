import unittest

from simulator.kv_cache import compute_block_hashes
from simulator.prefix_fixtures import generate_prefix_fixture


class PrefixFixtureTest(unittest.TestCase):
    def test_paired_scenarios_preserve_rows_and_vary_shared_prefix(self):
        rows = [
            dict(request_id=7, arrival_seconds=0.0, prompt_tokens=49, output_tokens=3),
            dict(request_id=2, arrival_seconds=0.1, prompt_tokens=49, output_tokens=2),
            dict(request_id=9, arrival_seconds=0.1, prompt_tokens=48, output_tokens=4),
        ]
        for scenario, shared in (("unrelated", 0), ("shared_system", 1), ("long_prefix", 2)):
            with self.subTest(scenario=scenario):
                fixture = generate_prefix_fixture(rows, scenario, seed=42)
                self.assertEqual(fixture, generate_prefix_fixture(rows, scenario, seed=42))
                self.assertNotEqual(fixture, generate_prefix_fixture(rows, scenario, seed=43))
                hashes = []
                for original, generated in zip(rows, fixture, strict=True):
                    tokens = generated["prompt_token_ids"]
                    self.assertEqual(len(tokens), original["prompt_tokens"])
                    self.assertEqual({key: generated[key] for key in original}, original)
                    hashes.append(compute_block_hashes(tokens, 16))
                for index, left in enumerate(hashes):
                    for right in hashes[index + 1:]:
                        self.assertEqual(left[:shared], right[:shared])
                        self.assertNotEqual(left[shared], right[shared])

    def test_identical_pair_and_block_boundaries(self):
        rows = [
            dict(request_id=i, arrival_seconds=0.0, prompt_tokens=n, output_tokens=1)
            for i, n in enumerate((33, 33, 48))
        ]
        fixture = generate_prefix_fixture(rows, "long_prefix", seed=42, identical_pair=(0, 1))
        first, second, third = [row["prompt_token_ids"] for row in fixture]
        self.assertEqual(first, second)
        self.assertEqual(first[:32], third[:32])
        self.assertNotEqual(first[32], third[32])
        self.assertEqual(len(compute_block_hashes(first, 16)), 2)

        short_rows = [dict(rows[0], prompt_tokens=n) for n in (15, 16, 17)]
        for row, complete_blocks in zip(short_rows, (0, 1, 1)):
            (generated,) = generate_prefix_fixture([row], "unrelated", seed=42)
            self.assertEqual(len(compute_block_hashes(generated["prompt_token_ids"], 16)), complete_blocks)
        with self.assertRaises(ValueError):
            generate_prefix_fixture([dict(rows[0], prompt_tokens=32)], "long_prefix", seed=42)
