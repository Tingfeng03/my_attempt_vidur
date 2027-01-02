"""Verify realized workload shapes and report coverage from V1 diagnostic records."""

from collections import defaultdict


CLASSES = ("uncached-prefill", "cached-prefill", "decode", "mixed")


def annotate_batches(workload, records):
    prompt_lengths = {str(row["request_id"]): row["prompt_tokens"] for row in workload}
    high_water = defaultdict(int)
    last_computed = {}
    apc = defaultdict(int)
    released = {}
    emitted = defaultdict(int)
    for record in records:
        before = record["before_schedule"]["requests"]
        after = record["after_schedule"]["requests"]
        for release in record.get("releases", ()):
            victim = release["victim"]
            if (before[victim]["output_tokens"] != emitted[victim]
                    or before[victim]["computed_tokens"] > high_water[victim]):
                raise ValueError(f"Call {record['step']}: release history mismatch for {victim}")
            released[victim] = (record["step"], high_water[victim], emitted[victim])
        work = []
        for request, query in record["selected"]:
            prompt = prompt_lengths[request]
            current = before[request]
            output = current["output_tokens"]
            context = after[request]["computed_tokens"] - query
            resumed = current["status"] == "PREEMPTED"
            if context < 0 or query < 1 or output != emitted[request]:
                raise ValueError(f"Call {record['step']}: inconsistent {request} progress")
            if current["status"] in ("WAITING", "PREEMPTED"):
                apc[request] = context
            elif context != current["computed_tokens"] or context != last_computed.get(request):
                raise ValueError(f"Call {record['step']}: running context changed for {request}")

            decode = output > 0 and context == prompt + output - 1 and query == 1
            prompt_positions = min(query, max(0, prompt - context))
            old_high = high_water[request]
            repeat = min(query, max(0, old_high - context))
            release = released.get(request)
            if resumed and release is not None and output != release[2]:
                raise ValueError(f"Call {record['step']}: output history changed for {request}")
            if resumed and release is None and "releases" in record:
                raise ValueError(f"Call {record['step']}: no release recorded for {request}")
            work.append(dict(
                request_id=request, operation="decode" if decode else "prefill",
                query_tokens=query, prior_context=context, apc_tokens=apc[request],
                output_before=output, prompt_positions=prompt_positions,
                continuation=(current["status"] == "RUNNING" and
                              0 < context < prompt and prompt_positions > 0),
                short_chunk=not decode and query < 64, resumed=resumed, repeated_tokens=repeat,
                high_water_before=old_high, release_step=release[0] if release else None,
            ))
            high_water[request] = max(old_high, context + query)
            last_computed[request] = context + query
            if resumed:
                released.pop(request, None)
        for request, count in record["emitted"].items():
            emitted[request] += count
        operations = {row["operation"] for row in work}
        if not operations:
            batch_class = None
        elif len(operations) == 2:
            batch_class = "mixed"
        elif "decode" in operations:
            batch_class = "decode"
        elif any(row["apc_tokens"] and row["prompt_positions"] for row in work):
            batch_class = "cached-prefill"
        else:
            batch_class = "uncached-prefill"
        record.update(batch_class=batch_class, request_work=work)


def shape_of(record):
    return tuple(sorted((row["operation"], row["query_tokens"], row["prior_context"],
                         row["apc_tokens"]) for row in record["request_work"]))


def verify_case(case, records):
    annotate_batches(case["workload"], records)
    if "expected" in case:
        expected = case["expected"]
        step = expected["step"]
        if step > len(records):
            raise ValueError(f"{case['name']}: target call {step} is missing")
        record = records[step - 1]
        actual = shape_of(record)
        target = tuple(sorted(map(tuple, expected["shape"])))
        if actual != target:
            raise ValueError(f"{case['name']} call {step}: expected {target}, got {actual}")
        if case["family"] == "continuation":
            for work in record["request_work"]:
                if (not work["continuation"] or work["apc_tokens"] or
                        work["high_water_before"] != work["prior_context"]):
                    raise ValueError(f"{case['name']} call {step}: earlier prompt computation "
                                     f"does not establish context for request {work['request_id']}")
        return [step]
    if case["family"] == "recomputation":
        witnesses = [record["step"] for record in records if any(
            row["resumed"] and row["repeated_tokens"] > 0 and row["release_step"] is not None
            and row["output_before"] > 0 for row in record["request_work"])]
        if not witnesses:
            raise ValueError(f"{case['name']}: no recomputation after release with preserved output")
        return witnesses
    return [record["step"] for record in records if record["batch_class"] is not None]


def add_coverage(coverage, run, records, selected_steps):
    selected = set(selected_steps)
    for record in records:
        if record["step"] in selected:
            samples = coverage[record["batch_class"]]
            shape = shape_of(record)
            samples.setdefault(shape, []).append([run, record["step"]])


def summarize_coverage(coverage):
    report = {}
    for kind in CLASSES:
        shapes = coverage[kind]
        report[kind] = dict(observations=sum(map(len, shapes.values())),
                            distinct_shapes=len(shapes),
                            witnesses=[dict(shape=shape, first=locations[0], count=len(locations))
                                       for shape, locations in sorted(shapes.items())])
    return report
