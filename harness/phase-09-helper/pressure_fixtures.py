"""Deterministic arrival schedules for the five pressure checks."""

from collections import Counter

from simulator.prefix_fixtures import generate_prefix_fixture


FIXTURES = {
    "shared-release": ((64, 64), (2, 3), (1, 1), 6, 96),
    "surviving-hits": ((80, 79, 33), (8, 3, 34), (1, 1, 2), 8, 192),
    "generated-hits": ((33, 33, 63, 63), (3, 34, 20, 18), (1, 3, 4, 4), 7, 128),
    "evicted-hits": ((33, 48, 64, 64), (34, 2, 34, 18), (1, 1, 3, 8), 7, 192),
    "repeated": ((47, 47, 33, 48), (8, 34, 20, 8), (1, 3, 3, 4), 6, 64),
}


def fixture(name):
    prompts, outputs, calls, capacity, budget = FIXTURES[name]
    rows = [
        dict(request_id=i, prompt_tokens=prompt, output_tokens=output, arrival_seconds=call - 1)
        for i, (prompt, output, call) in enumerate(zip(prompts, outputs, calls, strict=True))
    ]
    options = dict(capacity=capacity, budget=budget, slots=len(rows), arrivals=dict(Counter(calls)),
                   max_model_len=max(p + o for p, o in zip(prompts, outputs)), seed=9,
                   prefix_generator="long_prefix")
    return generate_prefix_fixture(rows, "long_prefix", seed=options["seed"]), options


def arrivals_at(name, step):
    return [str(i) for i, call in enumerate(FIXTURES[name][2]) if call == step]
