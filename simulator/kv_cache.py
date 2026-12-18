"""Account for KV-cache blocks used by active requests."""

from .models import Request, V1Request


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
        
