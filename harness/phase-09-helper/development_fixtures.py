"""Build and audit the controlled Phase 09 development workloads."""

from collections import Counter, defaultdict
import csv
from hashlib import sha256
from pathlib import Path
from random import Random

from simulator.prefix_fixtures import generate_prefix_fixture


SCENARIOS = ("unrelated", "shared-system", "long-prefix")
BLOCK_SIZE = 16
SEED = 9
SYSTEM_PREFIX = 64
DEFAULT_CSV = Path(__file__).resolve().parents[2] / "data/workloads/phase-02-development.csv"


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as source:
        rows = [
            dict(request_id=int(row["request_id"]), arrival_seconds=float(row["arrival_seconds"]),
                 prompt_tokens=int(row["prompt_tokens"]), output_tokens=int(row["output_tokens"]))
            for row in csv.DictReader(source)
        ]
    if len(rows) != 1000 or len({row["request_id"] for row in rows}) != 1000:
        raise ValueError("Phase 09 development needs the 1,000 unique Phase 02 requests")
    arrivals = [row["arrival_seconds"] for row in rows]
    if arrivals != sorted(arrivals):
        raise ValueError("Phase 02 development rows must be in arrival order")
    return rows


def group_assignments(rows, scenario, rng):
    by_length = defaultdict(list)
    for row in rows:
        by_length[row["prompt_tokens"]].append(row["request_id"])
    groups = {}
    depths = {}
    for length, ids in sorted(by_length.items()):
        rng.shuffle(ids)
        for index, request_id in enumerate(ids):
            if scenario == "shared-system":
                group, depth = f"system-{index % 8}", SYSTEM_PREFIX
            else:
                group, depth = f"long-{length}-{index % 4}", min(length * 3 // 4, 512)
            groups[request_id] = group
            depths[group] = depth
    return groups, depths


def audit_overlap(workload, groups, depths):
    """Inspect token sequences directly, without invoking the allocator."""
    prompts_by_group = defaultdict(list)
    for row in workload:
        prompts_by_group[groups[row["request_id"]]].append(row["prompt_token_ids"])
    first_blocks = set()
    report = {}
    for group, prompts in sorted(prompts_by_group.items()):
        depth = depths[group]
        first = prompts[0]
        if first[:BLOCK_SIZE] in first_blocks:
            raise ValueError(f"Groups share a first full block at {group}")
        first_blocks.add(first[:BLOCK_SIZE])
        if any(len(prompt) <= depth for prompt in prompts):
            raise ValueError(f"No distinct suffix space for {group}")
        if any(prompt[:depth] != first[:depth] for prompt in prompts):
            raise ValueError(f"Missing intended prefix in {group}")
        if len({prompt[depth] for prompt in prompts}) != len(prompts):
            raise ValueError(f"Unexpected common suffix token in {group}")
        report[group] = dict(requests=len(prompts), intended_prefix_tokens=depth,
                             observed_prefix_tokens=depth, prompt_lengths=sorted(set(map(len, prompts))))
    return report


def development_fixture(scenario, csv_path=DEFAULT_CSV):
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown development workload {scenario!r}")
    rows = read_rows(csv_path)
    rng = Random(SEED)
    if scenario == "unrelated":
        workload = generate_prefix_fixture(rows, scenario, seed=SEED)
        groups = {row["request_id"]: str(row["request_id"]) for row in rows}
        depths = dict.fromkeys(groups.values(), 0)
    else:
        groups, depths = group_assignments(rows, scenario, rng)
        vocabulary = range(16, 4096)
        markers = rng.sample(vocabulary, len(rows))
        prefixes = {
            group: (first, *rng.choices(vocabulary, k=depths[group] - 1))
            for group, first in zip(sorted(depths), rng.sample(vocabulary, len(depths)), strict=True)
        }
        workload = []
        for row, marker in zip(rows, markers, strict=True):
            prefix = prefixes[groups[row["request_id"]]]
            suffix = rng.choices(vocabulary, k=row["prompt_tokens"] - len(prefix) - 1)
            workload.append(dict(row, prompt_token_ids=(*prefix, marker, *suffix)))
    overlap = audit_overlap(workload, groups, depths)
    options = dict(capacity=None, slots=128, budget=2048, max_model_len=4096, arrivals=None,
                   seed=SEED, prefix_generator=scenario, source_sha256=sha256(csv_path.read_bytes()).hexdigest(),
                   overlap=overlap)
    return workload, options, groups
