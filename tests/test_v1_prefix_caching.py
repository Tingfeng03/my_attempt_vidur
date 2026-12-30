import unittest

from simulator.kv_cache import BlockPool, V1KVCacheAllocator, compute_block_hashes
from simulator.models import V1Request
from simulator.replica_scheduler import V1Scheduler


class V1PrefixCachingTest(unittest.TestCase):
    def test_identical_prompts_at_block_boundaries(self):
        cases = (
            (63, 48, 15),
            (64, 48, 16),
            (65, 64, 1),
        )

        for prompt_length, expected_reused, expected_scheduled in cases:
            with self.subTest(prompt_length=prompt_length):
                allocator = V1KVCacheAllocator(total_blocks=8, block_size=16)
                scheduler = V1Scheduler(
                    max_num_seqs=1,
                    max_num_batched_tokens=65,
                    kv_cache=allocator,
                    enable_prefix_caching=True,
                )
                prompt_ids = tuple(range(prompt_length))
                first = V1Request(0, 0.0, prompt_length, 1, prompt_token_ids=prompt_ids)
                second = V1Request(1, 0.0, prompt_length, 1, prompt_token_ids=prompt_ids)

                # Schedule and finish first with one supplied output ID.
                scheduler.add_request(first)
                batch_one = scheduler.schedule()
                self.assertIsNotNone(batch_one)
                self.assertEqual(
                    scheduler.on_batch_end(batch_one, {first.request_id: 999}),
                    [first]
                )
                # Schedule second after first releases its blocks.
                scheduler.add_request(second)
                batch_two = scheduler.schedule()
                self.assertIsNotNone(batch_two)
                # Check computed_before and num_tokens using the expected values.
                self.assertEqual(batch_two.computed_before, (expected_reused,))
                self.assertEqual(batch_two.num_tokens, [expected_scheduled])

    def test_partial_prefill_caches_only_full_blocks(self):
        allocator = V1KVCacheAllocator(total_blocks=8, block_size=16)
        scheduler = V1Scheduler(
            max_num_seqs=1,
            max_num_batched_tokens=20,
            kv_cache=allocator,
            enable_prefix_caching=True,
        )
        prompt_ids = tuple(range(48))
        first = V1Request(0, 0.0, 48, 1, prompt_token_ids=prompt_ids)
        second = V1Request(1, 0.0, 48, 1, prompt_token_ids=prompt_ids)

        scheduler.add_request(first)
        batch = scheduler.schedule()
        self.assertIsNotNone(batch)
        self.assertEqual(batch.num_tokens, [20])

        cached_block_ids, reused_tokens = allocator.get_computed_blocks(second)
        allocated_block_ids = allocator.get_block_ids(first.request_id)
        self.assertEqual(len(allocated_block_ids), 2)
        self.assertEqual(cached_block_ids, [allocated_block_ids[0]])
        self.assertEqual(reused_tokens, 16)

        self.assertEqual(scheduler.on_batch_end(batch), [])
        self.assertEqual(first.num_output_tokens, 0)

    def test_same_batch_prefix_reuse(self):
        allocator = V1KVCacheAllocator(total_blocks=8, block_size=16)
        scheduler = V1Scheduler(
            max_num_seqs=2,
            max_num_batched_tokens=64,
            kv_cache=allocator,
            enable_prefix_caching=True,
        )
        prompt_ids = tuple(range(33))
        first = V1Request(0, 0.0, 33, 1, prompt_token_ids=prompt_ids)
        second = V1Request(1, 0.0, 33, 1, prompt_token_ids=prompt_ids)
        scheduler.add_request(first)
        scheduler.add_request(second)

        batch = scheduler.schedule()
        self.assertIsNotNone(batch)
        self.assertEqual(batch.requests, [first, second])
        self.assertEqual(batch.computed_before, (0, 32))
        self.assertEqual(batch.num_tokens, [33, 1])
        self.assertEqual((first.num_computed_tokens, second.num_computed_tokens), (33, 33))

        first_blocks = allocator.get_block_ids(first.request_id)
        second_blocks = allocator.get_block_ids(second.request_id)
        self.assertEqual(len(first_blocks), 3)
        self.assertEqual(len(second_blocks), 3)
        self.assertEqual(first_blocks[:2], second_blocks[:2])
        self.assertNotEqual(first_blocks[2], second_blocks[2])
        for block_id in first_blocks[:2]:
            self.assertEqual(allocator.get_ref_count(block_id), 2)
        for block_id in (first_blocks[2], second_blocks[2]):
            self.assertEqual(allocator.get_ref_count(block_id), 1)

        completed = scheduler.on_batch_end(batch, {first.request_id: 901, second.request_id: 902})
        self.assertEqual(completed, [first, second])
        self.assertEqual((first.num_output_tokens, second.num_output_tokens), (1, 1))
        self.assertEqual(allocator.num_free_blocks, 8)

    def test_release_appends_blocks_in_reverse_request_order(self):
        allocator = V1KVCacheAllocator(total_blocks=5, block_size=16)
        first = V1Request(0, 0.0, 48, 1)
        allocator.reserve(first, 48)
        owned = allocator.get_block_ids(first.request_id)
        temporary = V1Request(1, 0.0, 1, 1)
        allocator.reserve(temporary, 1)
        allocator.release(temporary)
        free_head, free_tail = allocator.get_free_block_ids()

        allocator.release(first)

        self.assertEqual(allocator.get_free_block_ids(), (free_head, free_tail, *reversed(owned)))
        second = V1Request(2, 0.0, 1, 1)
        allocator.reserve(second, 1)
        self.assertEqual(allocator.get_block_ids(second.request_id), (free_head,))

    def test_eviction_removes_one_cached_copy_at_a_time(self):
        pool = BlockPool(2)
        first, second = pool.allocate(2)
        (block_hash,) = compute_block_hashes(tuple(range(16)), 16)
        for block_id in (first, second):
            pool.register_block(block_id, block_hash)
            pool.release([block_id])

        self.assertEqual(pool.get_cached_block(block_hash).block_id, first)
        self.assertEqual(pool.allocate(1), [first])
        self.assertEqual(pool.get_cached_block(block_hash).block_id, second)
        self.assertEqual(pool.allocate(1), [second])
        self.assertIsNone(pool.get_cached_block(block_hash))

    def test_missing_parent_stops_lookup_even_when_descendant_remains(self):
        allocator = V1KVCacheAllocator(total_blocks=3, block_size=16)
        ids = tuple(range(33))
        first = V1Request(0, 0.0, 33, 1, prompt_token_ids=ids)
        allocator.reserve(first, 32)
        allocator.cache_full_blocks(first, 0, 32)
        parent, child = allocator.get_block_ids(first.request_id)
        parent_hash, child_hash = compute_block_hashes(ids, 16)

        # Reclaim the parent alone while the descendant stays referenced.
        pool = allocator._block_pool
        pool.touch([child])
        allocator.release(first)
        self.assertEqual(pool.allocate(2)[-1], parent)
        self.assertEqual(pool.get_cached_block(child_hash).block_id, child)
        self.assertEqual(allocator.get_cached_prefix([parent_hash, child_hash]), [])

    def test_admission_counts_free_cached_hit_and_preserves_active_readers(self):
        allocator = V1KVCacheAllocator(total_blocks=4, block_size=16)
        ids = tuple(range(49))
        seed, reader, waiting = [
            V1Request(i, 0.0, 49, 1, prompt_token_ids=ids) for i in range(3)
        ]
        allocator.reserve(seed, 48)
        allocator.cache_full_blocks(seed, 0, 48)
        hits = allocator.get_block_ids(seed.request_id)
        allocator.reserve(reader, 0, hits[:2])
        blocker = V1Request(3, 0.0, 1, 1)
        allocator.reserve(blocker, 1)
        allocator.release(seed)

        self.assertEqual(allocator.get_free_block_ids(), hits[2:])
        self.assertEqual(allocator.get_computed_blocks(waiting), (list(hits), 48))
        self.assertFalse(allocator.can_reserve(waiting, 1, hits))
        with self.assertRaisesRegex(ValueError, "Insufficient KV-cache blocks"):
            allocator.reserve(waiting, 1, hits)
        self.assertEqual(allocator.get_free_block_ids(), hits[2:])
        self.assertEqual(allocator.get_computed_blocks(waiting), (list(hits), 48))
        self.assertEqual(tuple(map(allocator.get_ref_count, hits)), (1, 1, 0))
        self.assertEqual(allocator.get_block_ids(waiting.request_id), ())

        allocator.release(blocker)
        self.assertTrue(allocator.can_reserve(waiting, 1, hits))
        allocator.reserve(waiting, 1, hits)
        waiting_blocks = allocator.get_block_ids(waiting.request_id)
        self.assertEqual(waiting_blocks[:3], hits)
        self.assertEqual(len(waiting_blocks), 4)
        allocator.release(reader)
        self.assertEqual(tuple(map(allocator.get_ref_count, waiting_blocks)), (1, 1, 1, 1))
        self.assertEqual(allocator.num_free_blocks, 0)
        allocator.release(waiting)
        self.assertEqual(allocator.num_free_blocks, 4)

    def test_generated_block_reuse_requires_processing_and_matching_token_id(self):
        allocator = V1KVCacheAllocator(total_blocks=4, block_size=16)
        scheduler = V1Scheduler(1, 16, allocator, enable_prefix_caching=True)
        prompt = tuple(range(15))
        first = V1Request(0, 0.0, 15, 2, prompt_token_ids=prompt)
        matching = V1Request(1, 0.0, 17, 1, prompt_token_ids=prompt + (901, 903))
        different = V1Request(2, 0.0, 17, 1, prompt_token_ids=prompt + (999, 903))
        scheduler.add_request(first)

        prefill = scheduler.schedule()
        self.assertIsNotNone(prefill)
        self.assertEqual(scheduler.on_batch_end(prefill, {0: 901}), [])
        self.assertEqual(allocator.get_computed_blocks(matching), ([], 0))

        decode = scheduler.schedule()
        self.assertIsNotNone(decode)
        self.assertEqual(decode.num_tokens, [1])
        self.assertEqual(scheduler.on_batch_end(decode, {0: 902}), [first])
        self.assertEqual(allocator.get_computed_blocks(matching)[1], 16)
        self.assertEqual(allocator.get_computed_blocks(different), ([], 0))

    def test_missing_output_id_leaves_batch_safe_to_retry(self):
        allocator = V1KVCacheAllocator(total_blocks=4, block_size=16)
        scheduler = V1Scheduler(2, 32, allocator, enable_prefix_caching=True)
        first = V1Request(0, 0.0, 16, 1, prompt_token_ids=tuple(range(16)))
        second = V1Request(1, 0.0, 16, 1, prompt_token_ids=tuple(range(16, 32)))
        scheduler.add_request(first)
        scheduler.add_request(second)
        batch = scheduler.schedule()
        self.assertIsNotNone(batch)
        block_tables = [allocator.get_block_ids(r.request_id) for r in batch.requests]

        with self.assertRaisesRegex(ValueError, "Missing output token ID for request 1"):
            scheduler.on_batch_end(batch, {0: 901})

        self.assertEqual(scheduler.running, [first, second])
        self.assertEqual([r.num_output_tokens for r in batch.requests], [0, 0])
        self.assertEqual([r.output_token_ids for r in batch.requests], [[], []])
        self.assertEqual([allocator.get_block_ids(r.request_id) for r in batch.requests], block_tables)
        self.assertEqual(scheduler.on_batch_end(batch, {0: 901, 1: 902}), [first, second])
        self.assertEqual([first.output_token_ids, second.output_token_ids], [[901], [902]])
        self.assertEqual(allocator.num_free_blocks, 4)
