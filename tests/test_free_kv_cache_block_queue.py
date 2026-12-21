import unittest

from simulator.kv_cache import FreeKVCacheBlockQueue, KVCacheBlock


class KVCacheBlockQueueTest(unittest.TestCase):
    def assert_queue_order(self, queue, expected_blocks):
        self.assertEqual(queue.num_free_blocks, len(expected_blocks))
        chain = [
            queue.head,
            *expected_blocks,
            queue.tail,
        ]
        for left, right in zip(chain, chain[1:]):
            self.assertIs(left.next_free_block, right)
            self.assertIs(right.prev_free_block, left)

    def test_remove_middle_and_append(self):
        first, middle, last = [KVCacheBlock(i) for i in range(3)]
        queue = FreeKVCacheBlockQueue([first, middle, last])
        self.assert_queue_order(queue, [first, middle, last])

        queue.remove(middle)

        self.assert_queue_order(queue, [first, last])
        self.assertIsNone(middle.prev_free_block)
        self.assertIsNone(middle.next_free_block)

        queue.append(middle)

        self.assert_queue_order(queue, [first, last, middle])

    def test_remove_endpoints_and_reinsert_repeatedly(self):
        first, last = [KVCacheBlock(i) for i in range(2)]
        queue = FreeKVCacheBlockQueue([])
        self.assert_queue_order(queue, [])

        for removed, remaining in ((first, last), (last, first)):
            with self.subTest(removed=removed.block_id):
                queue.append(first)
                self.assert_queue_order(queue, [first])
                queue.append(last)
                self.assert_queue_order(queue, [first, last])

                queue.remove(removed)
                self.assert_queue_order(queue, [remaining])
                self.assertIsNone(removed.prev_free_block)
                self.assertIsNone(removed.next_free_block)
                queue.remove(remaining)
                self.assert_queue_order(queue, [])
                self.assertIsNone(remaining.prev_free_block)
                self.assertIsNone(remaining.next_free_block)
