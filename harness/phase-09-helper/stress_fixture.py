"""Build and audit the fixed heterogeneous Phase 09 workload."""

from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
from random import Random
from statistics import median

from development_fixtures import DEFAULT_CSV, read_rows


SEED = 93
TRIAL_CAPACITIES = (512, 256)
TILE_SIZE = 20
LONG_DEPTHS = {128: 99, 256: 195, 512: 387, 768: 509}
BRANCH_DEPTHS = (101, 117)
SYSTEM_DEPTH = 64
PATTERNS = {"unrelated": 200, "system": 300, "hierarchy": 300, "long": 200}


def stress_options(options, capacity):
    return dict(options, capacity=capacity, max_model_len=min(4096, capacity * 16))


def identify_tile(rows, tile, rng):
    """Assign roles in request order without moving rows or changing arrivals."""
    by_length = defaultdict(list)
    for row in rows:
        by_length[row["prompt_tokens"]].append(row["request_id"])
    identities = {}
    for lane, (length, ids) in enumerate(sorted(by_length.items())):
        role = (tile + lane) % 4
        locality, group = (
            ("hot", 0) if role < 2 else
            ("warm", (tile // 4) % 3) if role == 2 else
            ("cold", (tile // 4) % 8)
        )
        root = f"long-{length}-{locality}-{group}"
        identities[rng.choice(ids)] = ("long", locality, root, None)

    remaining = [r["request_id"] for r in rows if r["request_id"] not in identities]
    rng.shuffle(remaining)
    for request_id in remaining[:4]:
        identities[request_id] = ("unrelated", "cold", f"unrelated-{request_id}", None)
    for pattern, offset in (("system", 4), ("hierarchy", 10)):
        for index, request_id in enumerate(remaining[offset:offset + 6]):
            if index < 3:
                locality, group = "hot", tile % 2
            elif index < 5:
                locality, group = "warm", (tile + (index - 3) * 4) % 12
            else:
                locality, group = "cold", tile % 25
            root = f"{pattern}-{locality}-{group}"
            branch = (index + group) % 2 if pattern == "hierarchy" else None
            identities[request_id] = (pattern, locality, root, branch)
    return identities


def prefix_depth(pattern, length, branch):
    if pattern == "long":
        return LONG_DEPTHS[length]
    if branch is not None:
        return BRANCH_DEPTHS[branch]
    return SYSTEM_DEPTH


def measure_fixture(workload, identities):
    """Audit the observed tree, exact pairwise overlap and request-order locality."""
    roots = defaultdict(list)
    leaves = defaultdict(list)
    counts = Counter()
    by_time = defaultdict(Counter)
    for position, row in enumerate(workload, 1):
        pattern, locality, root, branch = identities[row["request_id"]]
        tokens = row["prompt_token_ids"]
        if len(tokens) != row["prompt_tokens"]:
            raise ValueError(f"Wrong prompt length for request {row['request_id']}")
        counts[pattern] += 1
        by_time[row["arrival_seconds"]][root] += 1
        roots[root].append((tokens, branch))
        leaves[(root, branch)].append((position, locality))
    if dict(counts) != PATTERNS:
        raise ValueError(f"Wrong stress pattern counts: {counts}")
    first_blocks = set()
    overlaps = Counter()
    for root, members in roots.items():
        first = members[0][0][:16]
        if first in first_blocks or any(tokens[:16] != first for tokens, _ in members):
            raise ValueError(f"Unexpected first-block overlap at {root}")
        first_blocks.add(first)
        for (left, branch), (right, other_branch) in combinations(members, 2):
            pattern = root.split("-", 1)[0]
            wanted = SYSTEM_DEPTH if branch != other_branch else prefix_depth(pattern, len(left), branch)
            observed = next((i for i, pair in enumerate(zip(left, right)) if pair[0] != pair[1]),
                            min(len(left), len(right)))
            if observed != wanted:
                raise ValueError(f"{root} expected {wanted} shared tokens, observed {observed}")
            overlaps[observed] += 1
    gaps = defaultdict(list)
    groups = {}
    for (root, branch), visits in leaves.items():
        positions = [position for position, _ in visits]
        locality = visits[0][1]
        distances = [right - left for left, right in zip(positions, positions[1:])]
        gaps[locality].extend(distances)
        name = root if branch is None else f"{root}/branch-{branch}"
        groups[name] = dict(requests=len(positions), locality=locality, return_gaps=distances)
    medians = {locality: median(gaps[locality]) for locality in ("hot", "warm", "cold")}
    if not medians["hot"] < medians["warm"] < medians["cold"]:
        raise ValueError(f"Unexpected stress locality: {medians}")
    hot_roots = {root for _, locality, root, _ in identities.values() if locality == "hot"}
    hot_bursts = sum(any(count > 1 and root in hot_roots for root, count in roots.items())
                     for roots in by_time.values())
    if hot_bursts == 0:
        raise ValueError("No simultaneous hot-group returns")
    return dict(pattern_counts=dict(counts), shared_depth_pairs=dict(sorted(overlaps.items())),
                median_return_gap=medians, arrival_groups_with_hot_bursts=hot_bursts, groups=groups)


def stress_fixture(csv_path=DEFAULT_CSV):
    rows = read_rows(csv_path)
    rng = Random(SEED)
    identities = {}
    for start in range(0, len(rows), TILE_SIZE):
        identities.update(identify_tile(rows[start:start + TILE_SIZE], start // TILE_SIZE, rng))
    vocab = list(range(16, 4096))
    markers = rng.sample(vocab, len(rows))
    marker_set = set(markers)
    shared_roots = sorted({root for pattern, _, root, _ in identities.values() if pattern != "unrelated"})
    first_tokens = rng.sample([token for token in vocab if token not in marker_set], len(shared_roots))
    prefixes = {}
    branches = {}
    workload = []
    for row, marker in zip(rows, markers, strict=True):
        pattern, _, root, branch = identities[row["request_id"]]
        if pattern != "unrelated":
            depth = prefix_depth(pattern, row["prompt_tokens"], None)
            if root not in prefixes:
                prefixes[root] = (first_tokens.pop(), *rng.choices(vocab, k=depth - 1))
            prefix = prefixes[root]
            if branch is not None:
                if (root, branch) not in branches:
                    extra = BRANCH_DEPTHS[branch] - SYSTEM_DEPTH
                    branches[root, branch] = (16 + branch, *rng.choices(vocab, k=extra - 1))
                prefix = (*prefix, *branches[root, branch])
        else:
            prefix = ()
        suffix = rng.choices(vocab, k=row["prompt_tokens"] - len(prefix) - 1)
        workload.append(dict(row, prompt_token_ids=(*prefix, marker, *suffix)))
    options = dict(arrivals=None, slots=128, budget=2048, seed=SEED,
                   source_sha256=sha256(csv_path.read_bytes()).hexdigest(),
                   generator=dict(tile_size=TILE_SIZE, system_depth=SYSTEM_DEPTH,
                                  branch_depths=BRANCH_DEPTHS, long_depths=LONG_DEPTHS),
                   audit=measure_fixture(workload, identities))
    return workload, options
