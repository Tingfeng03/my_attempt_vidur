"""Generate paired prompt fixtures for CPU and reference replay."""

from collections.abc import Sequence
from random import Random
from typing import Literal, TypedDict


class RequestRow(TypedDict):
    request_id: int
    arrival_seconds: float
    prompt_tokens: int
    output_tokens: int


class PrefixRequestRow(RequestRow):
    prompt_token_ids: tuple[int, ...]


def generate_prefix_fixture(
    rows: Sequence[RequestRow],
    scenario: Literal["unrelated", "shared_system", "long_prefix"],
    *,
    seed: int,
    block_size: int = 16,
    identical_pair: tuple[int, int] | None = None,
) -> list[PrefixRequestRow]:
    """Copy workload rows and add seeded prompt IDs in input order.

    Each call generates one group. The shared scenarios reuse one or two
    complete blocks respectively. An optional pair of request IDs can share
    the entire prompt in the long-prefix scenario.
    """
    shared_blocks = {"unrelated": 0, "shared_system": 1, "long_prefix": 2}
    if scenario not in shared_blocks:
        raise ValueError(f"Unknown prefix scenario: {scenario}")
    if block_size <= 0:
        raise ValueError("block_size must be positive")

    prefix_length = shared_blocks[scenario] * block_size
    lengths = {row["request_id"]: row["prompt_tokens"] for row in rows}
    if len(lengths) != len(rows):
        raise ValueError("Request IDs must be unique")
    if any(length <= prefix_length for length in lengths.values()):
        raise ValueError("Each prompt must leave room for a distinct suffix")

    if identical_pair is not None:
        first, second = identical_pair
        if (
            scenario != "long_prefix"
            or first == second
            or first not in lengths
            or second not in lengths
            or lengths[first] != lengths[second]
        ):
            raise ValueError("An identical pair needs two distinct long-prefix requests of equal length")

    rng = Random(seed)
    token_ids = range(16, 4096)
    markers = rng.sample(token_ids, len(rows))
    prefix = tuple(rng.choice(token_ids) for _ in range(prefix_length))
    prompts = {}
    for row, marker in zip(rows, markers):
        remaining = row["prompt_tokens"] - prefix_length - 1
        suffix = tuple(rng.choice(token_ids) for _ in range(remaining))
        prompts[row["request_id"]] = prefix + (marker,) + suffix

    if identical_pair is not None:
        first, second = identical_pair
        prompts[second] = prompts[first]

    return [
        PrefixRequestRow(**row, prompt_token_ids=prompts[row["request_id"]])
        for row in rows
    ]
