"""Frozen Phase 10 experiment designs and deterministic workload generation."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from random import Random

from development_fixtures import audit_overlap, development_fixture
from pressure_fixtures import fixture as pressure_fixture


DESIGNS = {
    "development": {
        "uncached": [(48, 512), (64, 768)],
        "cached": [(128, 1536), (1984, 2048)],
        "decode-concurrency": [(2, 32), (4, 48)],
        "decode-context": [(128, 1024), (256, 1536)],
        "mixed": [(1, 33), (4, 52)],
        "continuation": [(128, 256), (384, 640)],
    },
    "reserved": {
        "uncached": [(56, 448), (80, 640)],
        "cached": [(160, 1408), (1792, 2016)],
        "decode-concurrency": [(3, 24), (6, 40)],
        "decode-context": [(192, 896), (320, 1280)],
        "mixed": [(2, 30), (5, 45)],
        "continuation": [(192, 384), (576, 768)],
    },
}
CONTROLS = {
    "development": dict(cached_chunks=(96, 80), decode_contexts=(48, 40),
                        decode_sizes=(2, 1), mixed_totals=(65, 116),
                        mixed_contexts=(48, 32), chunk_budget=128, chunk_sizes=(128, 48)),
    "reserved": dict(cached_chunks=(112, 88), decode_contexts=(64, 44),
                     decode_sizes=(2, 1), mixed_totals=(78, 125),
                     mixed_contexts=(52, 36), chunk_budget=192, chunk_sizes=(144, 56)),
}
DEFAULT_OPTIONS = dict(capacity=None, budget=2048, slots=128, max_model_len=4096)
FULL_REPETITIONS = 3
CONTROLLED_REPETITIONS = 8


def digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256(encoded).hexdigest()


class ControlledWorkload:
    def __init__(self, seed):
        self.rng = Random(seed)
        self.markers = iter(self.rng.sample(range(16, 4096), 256))
        self.rows = []
        self.calls = Counter()

    def add(self, prompt, call, *, outputs=1, prefix=()):
        length = prompt - len(prefix)
        suffix = (next(self.markers), *self.rng.choices(range(16, 4096), k=length - 1))
        if length < 1 or (self.rows and call < self.rows[-1]["arrival_seconds"] + 1):
            raise ValueError("Invalid prompt suffix or request order")
        request = str(len(self.rows))
        self.rows.append(dict(request_id=request, prompt_tokens=prompt, output_tokens=outputs,
                              arrival_seconds=call - 1, prompt_token_ids=prefix + suffix))
        self.calls[call] += 1
        return request

    def cached(self, contexts, chunks, *, outputs=1):
        prefixes = []
        for call, context in enumerate(contexts, 1):
            self.add(context, call)
            prefixes.append(self.rows[-1]["prompt_token_ids"])
        step = len(prefixes) + 1
        for prefix, chunk in zip(prefixes, chunks, strict=True):
            self.add(len(prefix) + chunk, step, outputs=outputs, prefix=prefix)
        return step, [("prefill", q, c, c) for c, q in zip(contexts, chunks, strict=True)]

    def decode(self, contexts):
        for context in contexts:
            self.add(context, 1, outputs=2)
        return 2, [("decode", 1, context, 0) for context in contexts]


def make_controlled(split, family, index, value, seed):
    fixture = ControlledWorkload(seed)
    control = CONTROLS[split]
    options = dict(DEFAULT_OPTIONS, seed=seed)
    if family == "uncached":
        fixture.add(value, 1)
        step, shape = 1, [("prefill", value, 0, 0)]
    elif family == "cached":
        step, shape = fixture.cached([value] * 2, [control["cached_chunks"][index]] * 2)
    elif family == "decode-concurrency":
        step, shape = fixture.decode([control["decode_contexts"][index]] * value)
    elif family == "decode-context":
        step, shape = fixture.decode([value] * control["decode_sizes"][index])
    elif family == "mixed":
        step, shape = fixture.decode([control["mixed_contexts"][index]] * value)
        chunk = control["mixed_totals"][index] - value
        fixture.add(chunk, step)
        shape.append(("prefill", chunk, 0, 0))
    elif family == "continuation":
        options["budget"] = control["chunk_budget"]
        chunk = control["chunk_sizes"][index]
        fixture.add(value + chunk, 1)
        step, shape = value // options["budget"] + 1, [("prefill", chunk, value, 0)]
    elif family == "prefill-context-assignment":
        step, shape = fixture.cached(value, (512, 64) if split == "development" else (448, 80))
    elif family == "decode-context-distribution":
        step, shape = fixture.decode(value)
    else:
        raise ValueError(f"Unknown experiment {family}")
    # Encode a contiguous intake schedule, including calls with no arrivals.
    options["arrivals"] = [fixture.calls[step] for step in range(1, max(fixture.calls) + 1)]
    return fixture.rows, options, dict(step=step, shape=shape)


def reserved_long_prefix():
    seed = 1010
    rng = Random(seed)
    depths = {group: (96, 160, 256, 352)[group % 4] for group in range(16)}
    vocabulary = range(16, 4096)
    markers = rng.sample(vocabulary, 1000)
    first_tokens = rng.sample(vocabulary, len(depths))
    prefixes = {group: (first_tokens[group], *rng.choices(vocabulary, k=depth - 1))
                for group, depth in depths.items()}
    rows, groups = [], {}
    for request, marker in enumerate(markers):
        burst, slot = divmod(request, 20)
        group = (slot + burst * 3) % len(depths)
        prompt = (208, 336, 592, 912)[group % 4] + 16 * (burst % 3)
        prefix = prefixes[group]
        tokens = (*prefix, marker, *rng.choices(vocabulary, k=prompt - len(prefix) - 1))
        rows.append(dict(request_id=request, arrival_seconds=burst * 0.075 + (slot // 12) * 0.012,
                         prompt_tokens=prompt, output_tokens=(19, 35, 57, 73)[(request + burst) % 4],
                         prompt_token_ids=tokens))
        groups[request] = group
    return rows, dict(DEFAULT_OPTIONS, seed=seed, overlap=audit_overlap(rows, groups, depths))


def development_followup_cases():
    cases = []
    for family, contexts, seed in (
        ("decode-context", (128, 3840), 1102),
        ("continuation", (512, 3584), 1103),
    ):
        pair = f"{family}-3"
        for side, context in zip(("base", "variant"), contexts, strict=True):
            fixture = ControlledWorkload(seed)
            options = dict(DEFAULT_OPTIONS, seed=seed)
            if family == "decode-context":
                # Prime independent prefixes so every request reaches its first decode together.
                options["budget"] = 4096
                step, _ = fixture.cached([context] * 28, [16] * 28, outputs=2)
                step += 1
                shape = [("decode", 1, context + 16, context)] * 28
            else:
                options["budget"] = 512
                chunk = 496
                fixture.add(context + chunk, 1)
                step = context // options["budget"] + 1
                shape = [("prefill", chunk, context, 0)]
            options["arrivals"] = [fixture.calls[i] for i in range(1, max(fixture.calls) + 1)]
            cases.append(dict(name=f"{pair}-{side}", pair=pair, side=side, family=family,
                              expected=dict(step=step, shape=shape), workload=fixture.rows,
                              options=options, repetitions=CONTROLLED_REPETITIONS))
    pair = "continuation-4"
    for side, prior_calls in (("base", 0), ("variant", 3)):
        budget, initial_chunk, chunk = 1024, 32, 960
        context = initial_chunk + prior_calls * budget
        options = dict(DEFAULT_OPTIONS, seed=1104, budget=budget, arrivals=[2])
        fixture = ControlledWorkload(options["seed"])
        # The first request consumes the initial budget except for the target's first chunk.
        fixture.add(budget - initial_chunk, 1)
        fixture.add(context + chunk, 1)
        expected = dict(step=2 + prior_calls, shape=[("prefill", chunk, context, 0)])
        cases.append(dict(name=f"{pair}-{side}", pair=pair, side=side, family="continuation",
                          expected=expected, workload=fixture.rows, options=options,
                          repetitions=CONTROLLED_REPETITIONS))
    cases.extend([dict(case, name=f"{pair}-warmed-{case['side']}", pair=f"{pair}-warmed",
                       worker_warmup_repetitions=8)
                  for case in cases if case["pair"] == pair])
    return cases


def cases_for(split, *, include_followups=True):
    cases = []
    natural = ("unrelated", "shared-system") if split == "development" else ("long-prefix",)
    for name in natural:
        workload, options, *_ = (development_fixture(name) if split == "development"
                                 else reserved_long_prefix())
        cases.append(dict(name=name, family="continuous", workload=workload, options=options,
                          repetitions=FULL_REPETITIONS))
    extras = (
        {"prefill-context-assignment": [((2048, 128), (128, 2048))],
         "decode-context-distribution": [((512, 512), (128, 896))]}
        if split == "development" else
        {"prefill-context-assignment": [((1792, 192), (192, 1792))],
         "decode-context-distribution": [((640, 640), (256, 1024))]}
    )
    for ordinal, (family, pairs) in enumerate((DESIGNS[split] | extras).items()):
        for index, pair in enumerate(pairs):
            for side, value in zip(("base", "variant"), pair, strict=True):
                seed = (100 if split == "development" else 200) + ordinal * 4 + index
                workload, options, expected = make_controlled(split, family, index, value, seed)
                label = f"{family}-{index + 1}"
                cases.append(dict(name=f"{label}-{side}", pair=label, side=side,
                                  family=family, expected=expected, workload=workload, options=options,
                                  repetitions=FULL_REPETITIONS if family in extras
                                  else CONTROLLED_REPETITIONS))
    if split == "development":
        workload, options = pressure_fixture("repeated")
        counts = options["arrivals"]
        options["arrivals"] = [counts.get(step, 0) for step in range(1, max(counts) + 1)]
        cases.append(dict(name="recomputation", family="recomputation", workload=workload,
                          options=options, repetitions=FULL_REPETITIONS))
        if include_followups:
            cases.extend(development_followup_cases())
    return cases


def freeze_definitions(splits):
    return {split: [
        dict(name=case["name"], repetitions=case["repetitions"], definition_sha256=digest(case))
        for case in cases
    ] for split, cases in splits.items()}


def execution_groups(cases):
    groups = defaultdict(list)
    for case in cases:
        options = case["options"]
        config = tuple(options[key] for key in DEFAULT_OPTIONS)
        groups[config, case.get("worker_warmup_repetitions", 0)].append(case)
    return list(groups.values())
