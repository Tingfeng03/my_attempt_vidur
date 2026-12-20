"""Account for KV-cache blocks used by active requests."""

from collections import deque
from dataclasses import dataclass

from .models import Request, V1Request


@dataclass
class KVCacheBlock:
    block_id: int
    ref_count: int = 0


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

class V1KVCacheAllocator:
    def __init__(self, total_blocks: int, block_size: int) -> None:
        self.total_blocks = total_blocks
        self.block_size = block_size
        self._blocks: list[KVCacheBlock] = [KVCacheBlock(i, 0) for i in range(total_blocks)]
        self._free_block_ids: deque[int] = deque(range(total_blocks))
        self._block_tables: dict[int, list[int]] = {} # request_id to block mapping

    @property
    def num_free_blocks(self) -> int:
        return len(self._free_block_ids)

    def get_block_ids(self, request_id: int) -> tuple[int, ...]:
        return tuple(self._block_tables.get(request_id, ()))

    def get_ref_count(self, block_id: int) -> int:
        for block in self._blocks:
            if (block.block_id == block_id):
                return block.ref_count

        return 0

    def get_free_block_ids(self) -> tuple[int, ...]:
        return tuple(self._free_block_ids)

    def can_reserve(self, request: V1Request, scheduled_tokens: int) -> bool:
        total_tokens = request.num_computed_tokens + scheduled_tokens
        required_blocks = (total_tokens + self.block_size - 1) // self.block_size
        owned_blocks = len(self._block_tables.get(request.request_id, ()))

        return required_blocks - owned_blocks <= self.num_free_blocks

    def reserve(self, request: V1Request, scheduled_tokens: int) -> None:
        if not self.can_reserve(request, scheduled_tokens):
            raise ValueError("Insufficient KV-cache blocks")

        total_tokens = request.num_computed_tokens + scheduled_tokens
        required_blocks = (total_tokens + self.block_size - 1) // self.block_size
        owned_blocks = len(self._block_tables.get(request.request_id, ()))
        block_needed = required_blocks - owned_blocks

        if (block_needed > 0):
            new_block_list = []
            for i in range(block_needed):
                block_id = self._free_block_ids.popleft()
                self._blocks[block_id].ref_count += 1
                new_block_list.append(block_id)

            block_list = self._block_tables.setdefault(request.request_id, [])
            block_list.extend(new_block_list)

    def release(self, request: V1Request) -> None:
        block_list = self._block_tables.pop(request.request_id, None)

        if block_list is None:
            return

        for block_id in reversed(block_list):
            block = self._blocks[block_id]
            block.ref_count -= 1
            if (block.ref_count == 0):
                self._free_block_ids.append(block_id)