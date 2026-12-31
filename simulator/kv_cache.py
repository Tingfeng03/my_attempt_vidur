"""Account for KV-cache blocks used by active requests."""

from collections import Counter
from dataclasses import dataclass, field
from hashlib import sha256

from .models import Request, V1Request


@dataclass
class KVCacheBlock:
    block_id: int
    ref_count: int = 0
    block_hash: bytes | None = None

    prev_free_block: "KVCacheBlock | None" = field(default=None, repr=False, compare=False)
    next_free_block: "KVCacheBlock | None" = field(default=None, repr=False, compare=False)

class FreeKVCacheBlockQueue:
    """Track free physical blocks in allocation order."""

    def __init__(self, blocks: list[KVCacheBlock]) -> None:
        self.head = KVCacheBlock(-1)
        self.tail = KVCacheBlock(-1)
        self.head.next_free_block = self.tail
        self.tail.prev_free_block = self.head
        self.num_free_blocks = 0
        for block in blocks:
            self.append(block)

    def remove(self, block: KVCacheBlock) -> None:
        """Unlink a real block belonging to this queue."""
        previous = block.prev_free_block
        following = block.next_free_block
        if previous is None or following is None:
            raise ValueError("Cannot remove a detached block or queue sentinel")
        previous.next_free_block = following
        following.prev_free_block = previous
        block.prev_free_block = None
        block.next_free_block = None
        self.num_free_blocks -= 1

    def append(self, block: KVCacheBlock) -> None:
        """Add a detached block at the tail."""
        if block.prev_free_block is not None or block.next_free_block is not None:
            raise ValueError("Cannot append a block that is already linked")
        tail = self.tail
        previous = tail.prev_free_block
        assert previous is not None
        previous.next_free_block = block
        block.prev_free_block = previous
        block.next_free_block = tail
        tail.prev_free_block = block
        self.num_free_blocks += 1

    def popleft(self) -> KVCacheBlock:
        if self.num_free_blocks == 0:
            raise IndexError("Cannot pop from an empty free block queue")
        first_block = self.head.next_free_block
        self.remove(first_block)
        return first_block

    def top(self) -> KVCacheBlock | None:
        if (self.num_free_blocks == 0):
            return None

        return self.head.next_free_block

class BlockPool:
    def __init__(self, total_blocks: int) -> None:
        self._blocks: list[KVCacheBlock] = [KVCacheBlock(i, 0) for i in range(total_blocks)]
        self._free_blocks = FreeKVCacheBlockQueue(self._blocks)
        self._cached_blocks: dict[bytes, dict[int, KVCacheBlock]] = {} # two request with same content may have the same hash

    @property
    def num_free_blocks(self) -> int:
        return self._free_blocks.num_free_blocks
 
    def allocate(self, num_blocks: int) -> list[int]:
        if (num_blocks > self.num_free_blocks):
            raise ValueError("Number of blocks exceeds capacity")
        block_list = []
        for _ in range(num_blocks):
            block = self._free_blocks.popleft()
            self._evict_cached_block(block)
            block.ref_count += 1
            block_list.append(block.block_id)

        return block_list

    def _evict_cached_block(self, block: KVCacheBlock) -> None:
        if block.block_hash is None:
            return

        block_dict = self._cached_blocks.get(block.block_hash, {})
        del block_dict[block.block_id]

        if not block_dict:
            del self._cached_blocks[block.block_hash]

        block.block_hash = None

    def release(self, block_ids: list[int]) -> None:
        # validate the entire release before modifying
        for block_id, release_count in Counter(block_ids).items():
            # no negative index
            if not 0 <= block_id < len(self._blocks):
                raise IndexError(f"Invalid Block Id: {block_id}")
            if release_count > self._blocks[block_id].ref_count:
                raise ValueError(f"Too many releases for block {block_id}")
                            
        for block_id in reversed(block_ids):
            block = self._blocks[block_id]
            block.ref_count -= 1
            if (block.ref_count == 0):
                self._free_blocks.append(block)

    def get_ref_count(self, block_id: int) -> int:
        return self._blocks[block_id].ref_count
    
    def get_free_block_ids(self) -> tuple[int, ...]:
        free_block_ids = []
        cur = self._free_blocks.top()
        while cur is not None and cur is not self._free_blocks.tail:
            free_block_ids.append(cur.block_id)
            cur = cur.next_free_block

        return tuple(free_block_ids)

    def register_block(self, block_id: int, block_hash: bytes) -> None:
        block = self._blocks[block_id]
        if block.block_hash is not None and block.block_hash != block_hash: # defensive check
            raise ValueError("Block already registered under different hash")
        block.block_hash = block_hash
        block_dict = self._cached_blocks.setdefault(block_hash, {})
        block_dict[block_id] = block

    def get_cached_block(self, block_hash: bytes) -> KVCacheBlock | None:
        block_dict = self._cached_blocks.get(block_hash, {})
        return next(iter(block_dict.values()), None)

    def touch(self, block_ids: list[int]) -> None:
        for block_id in block_ids:
            block = self._blocks[block_id]

            if block.ref_count == 0:
                self._free_blocks.remove(block)

            block.ref_count += 1

    def get_block_hash(self, block_id: int) -> bytes:
        return self._blocks[block_id].block_hash

class KVCacheAllocator:
    def __init__(self, total_blocks: int, block_size: int) -> None:
        self.total_blocks = total_blocks
        self.block_size = block_size
        self.cached_tokens: dict[int, int] = {}

    def _blocks(self, tokens: int) -> int:
        # same as math.ceil(tokens / block size)
        return (tokens + self.block_size - 1) // self.block_size

    def can_reserve(self, request: Request | V1Request, additional_tokens: int) -> bool:
        """Check whether the request's cached context can grow."""
        current = self.cached_tokens.get(request.request_id, 0) # 0 is the default 
        blockUsed = sum(self._blocks(n) for n in self.cached_tokens.values())
        blockNeeded = self._blocks(current + additional_tokens) - self._blocks(current)
        return blockUsed + blockNeeded <= self.total_blocks

    def reserve(self, request: Request | V1Request, additional_tokens: int) -> None:
        """Reserve blocks for additional cached tokens."""
        if not self.can_reserve(request, additional_tokens):
            raise ValueError("Insufficient KV-cache blocks")
        
        self.cached_tokens[request.request_id] = self.cached_tokens.get(request.request_id, 0) + additional_tokens

    def release(self, request: Request | V1Request) -> None:
        """Free the blocks held by a completed request."""
        self.cached_tokens.pop(request.request_id)

def compute_block_hashes(
    token_ids: tuple[int, ...],
    block_size: int,
    previous_hash: bytes | None = None,
) -> list[bytes]:
    parent_hash = previous_hash if previous_hash is not None else b""
    blocks = [
        token_ids[i : i + block_size] for i in range(0, len(token_ids), block_size) 
        if len(token_ids[i : i + block_size]) == block_size
    ]
    blocks_hashes = []
    for block in blocks:
        block_bytes = b"".join(
            token_id.to_bytes(4, byteorder="big") for token_id in block
        )
        block_identity = sha256(parent_hash + block_bytes).digest()
        blocks_hashes.append(block_identity)
        parent_hash = block_identity

    return blocks_hashes
    

class V1KVCacheAllocator:
    def __init__(self, total_blocks: int, block_size: int) -> None:
        self.total_blocks = total_blocks
        self.block_size = block_size
        self._block_pool = BlockPool(total_blocks)
        self._block_tables: dict[int, list[int]] = {} # request_id to block mapping

    @property
    def num_free_blocks(self) -> int:
        return self._block_pool.num_free_blocks

    def get_block_ids(self, request_id: int) -> tuple[int, ...]:
        return tuple(self._block_tables.get(request_id, ()))

    def get_ref_count(self, block_id: int) -> int:
        return self._block_pool.get_ref_count(block_id)

    def get_free_block_ids(self) -> tuple[int, ...]:
        return self._block_pool.get_free_block_ids()

    def can_reserve(
        self, 
        request: V1Request, 
        scheduled_tokens: int,
        cached_block_ids: tuple[int, ...] = (),
    ) -> bool:
        # block in cached_block_ids with 0 ref_count (need to be reclaimed)
        reclaimed_blocks = len([id for id in cached_block_ids if self.get_ref_count(id) == 0])
        fresh_blocks = self._num_free_blocks(request, scheduled_tokens, len(cached_block_ids))

        return reclaimed_blocks + fresh_blocks <= self.num_free_blocks

    def reserve(
        self, 
        request: V1Request, 
        scheduled_tokens: int,
        cached_block_ids: tuple[int, ...] = (),
    ) -> None:
        if not self.can_reserve(request, scheduled_tokens, cached_block_ids):
            raise ValueError("Insufficient KV-cache blocks")

        fresh_blocks = self._num_free_blocks(request, scheduled_tokens, len(cached_block_ids))

        # acquire cached blocks
        self._block_pool.touch(list(cached_block_ids))
    
        block_list = self._block_tables.setdefault(request.request_id, [])
        block_list.extend(cached_block_ids)

        if (fresh_blocks > 0):
            new_block_list = self._block_pool.allocate(fresh_blocks)

            block_list.extend(new_block_list)

    def _num_free_blocks(
        self, 
        request: V1Request, 
        scheduled_tokens: int,
        num_cached_block_ids: int = 0, # the blocks are not part of num_computed_tokens yet    
    ) -> int:
        cached_tokens = num_cached_block_ids * self.block_size
        # total tokens = sum of previously computed token, cached_tokens, newly scheduled tokens
        total_tokens = request.num_computed_tokens + cached_tokens + scheduled_tokens
        required_blocks = (total_tokens + self.block_size - 1) // self.block_size

        owned_blocks = len(self._block_tables.get(request.request_id, ()))
        # number of new block needed
        fresh_blocks = required_blocks - owned_blocks - num_cached_block_ids

        return fresh_blocks


    def release(self, request: V1Request) -> None:
        block_list = self._block_tables.pop(request.request_id, None)

        if block_list is None:
            return

        self._block_pool.release(block_list)

    def get_cached_prefix(self, block_hashes: list[bytes]) -> list[int]:
        matched_id = []

        for block_hash in block_hashes:
            cached_block = self._block_pool.get_cached_block(block_hash)
            if cached_block is None:
                break

            matched_id.append(cached_block.block_id)

        return matched_id

    def get_computed_blocks(self, request: V1Request) -> tuple[list[int], int]:
        """Find cacheable prefix tokens"""
        if request.prompt_token_ids is None:
            raise ValueError("Invalid prompt token id")

        # In vllm, the final known token needs computation to produce the next logits.
        token_ids = request.prompt_token_ids + tuple(request.output_token_ids)
        max_cacheable_block = (len(token_ids) - 1) // self.block_size
        block_hashes = compute_block_hashes(token_ids, self.block_size)

        # limit hashes to max_cacheable_block        
        matched_block_ids = self.get_cached_prefix(block_hashes[:max_cacheable_block])

        reused_token_count = len(matched_block_ids) * self.block_size

        return (matched_block_ids, reused_token_count)

    def cache_full_blocks(
        self, 
        request: V1Request,
        computed_before: int,
        computed_after: int,
    ) -> None:
        """register the block into cache after a successful reserve"""
        start_block = computed_before // self.block_size
        end_block = computed_after // self.block_size

        if start_block >= end_block:
            return

        token_ids = request.prompt_token_ids + tuple(request.output_token_ids)
        completed_block_ids = [self.get_block_ids(request.request_id)[i] for i in range(start_block, end_block)]
        completed_token_ids = [token_ids[i] for i in range(start_block * self.block_size, end_block * self.block_size)]

        previous_hash = None
        if start_block > 0:
            previous_id = self.get_block_ids(request.request_id)[start_block - 1]
            previous_hash = self._block_pool.get_block_hash(previous_id)

        block_hashes = compute_block_hashes(tuple(completed_token_ids), self.block_size, previous_hash)

        for block_id, block_hash in zip(completed_block_ids, block_hashes):
            self._block_pool.register_block(block_id, block_hash)
