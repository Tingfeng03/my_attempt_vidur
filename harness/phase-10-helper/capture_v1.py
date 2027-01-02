"""Verify Phase 10 batch measurement on the pinned V1 reference engine."""

from collections import defaultdict
from contextlib import contextmanager
from functools import partial
import gzip
import json
from pathlib import Path, PurePosixPath
import runpy
import sys
from uuid import uuid4

import modal

REMOTE = PurePosixPath("/root/phase10")
GPU_MISMATCH = "Incompatible Phase 10 reference GPU"
app = modal.App("phase-10-vllm-v1-batch-timing")
image = None
if modal.is_local():
    HELPER = Path(__file__).resolve().parent
    ROOT = HELPER.parents[1]
    reference = ROOT / "harness/phase-08-helper/capture_v1.py"
    image = runpy.run_path(str(reference))["image"].add_local_file(
        str(reference), str(REMOTE / "phase08_capture.py"))
    for filename in ("timed_workload.py", "timing_validation.py"):
        image = image.add_local_file(str(HELPER / filename), str(REMOTE / filename))


def verify_drain(engine, scheduler, capacity):
    pool = scheduler.kv_cache_manager.block_pool
    free_blocks = pool.get_num_free_blocks()
    if (engine.has_unfinished_requests() or scheduler.requests or scheduler.running
            or scheduler.waiting or free_blocks != capacity):
        raise RuntimeError(f"Engine did not drain to {capacity} usable KV blocks (free={free_blocks})")
    return {"free_blocks": free_blocks, "drained": True}


def reset_cache(engine, scheduler, capacity):
    state = verify_drain(engine, scheduler, capacity)
    if not scheduler.reset_prefix_cache():
        raise RuntimeError("Could not reset APC after draining the engine")
    verify_drain(engine, scheduler, capacity)
    blocks = scheduler.kv_cache_manager.block_pool.blocks
    cached = sum(block.block_hash is not None for block in blocks)
    if cached:
        raise RuntimeError(f"APC reset left {cached} cached blocks")
    return dict(state, cached_blocks=cached)


def open_reference(reference, name, options):
    engine, scheduler, runner, manifest = reference["create_reference"](name, True, options)
    effective = manifest["effective"]
    if (effective["speculative_decoding"] or effective["async_scheduling"]
            or engine.engine_core.engine_core.batch_queue is not None):
        raise RuntimeError("Timing requires synchronous steps with a single active batch")
    effective["max_active_batches"] = 1
    return engine, scheduler, runner, manifest


@app.function(image=image, gpu="A100-80GB", timeout=1200,
              secrets=[modal.Secret.from_name("phase-03-huggingface")])
def capture_experiments(split, runs, warmup_cases=()):
    import torch
    from modal.experimental import stop_fetching_inputs
    from vllm import SamplingParams

    sys.path.insert(0, str(REMOTE))
    from timed_workload import diagnostic_pass, time_workload
    from timing_validation import join_measurements, replay_arrivals, validate_completions

    reference = runpy.run_path(str(REMOTE / "phase08_capture.py"), run_name="phase08_capture")
    gpu_count = torch.cuda.device_count()
    gpu_name = torch.cuda.get_device_name(0) if gpu_count else None
    if gpu_count != 1 or gpu_name != reference["EXPECTED_GPU"]:
        stop_fetching_inputs()
        raise RuntimeError(f"{GPU_MISMATCH}: {gpu_count} x {gpu_name}")
    first, _ = runs[0]
    engine, scheduler, runner, environment = open_reference(reference, first["name"], first["options"])
    capacity = environment["effective"]["usable_kv_blocks"]
    if warmup_cases:
        # Warm both shapes before either one's first recorded repetition.
        for _ in range(warmup_cases[0]["worker_warmup_repetitions"]):
            for case in warmup_cases:
                reset_cache(engine, scheduler, capacity)
                time_workload(engine, scheduler, case["workload"], SamplingParams,
                              intake_counts=case["options"]["arrivals"], collect=False)
        verify_drain(engine, scheduler, capacity)
    payloads = []
    for case, repetition in runs:
        workload, options = case["workload"], case["options"]
        fixed_intake = options.get("arrivals")
        # Warm this shape after a cold reset, then restore the same starting
        # state. Any explicit priming requests are replayed in both passes.
        reset_cache(engine, scheduler, capacity)
        time_workload(engine, scheduler, workload, SamplingParams,
                      intake_counts=fixed_intake, collect=False)
        initial = reset_cache(engine, scheduler, capacity)
        timing, elapsed = time_workload(engine, scheduler, workload, SamplingParams,
                                       intake_counts=fixed_intake)
        timed_drain = verify_drain(engine, scheduler, capacity)
        completions = validate_completions(workload, timing)
        replay = replay_arrivals(workload, timing)
        diagnostic_start = reset_cache(engine, scheduler, capacity)
        track_releases = case["family"] == "recomputation"
        trace = partial(reference["capture_trace"], observe_transitions=track_releases,
                        include_free_order=track_releases)
        diagnostic_initial, traced, forward = diagnostic_pass(
            engine, scheduler, runner.model, workload, replay, trace, torch.cuda)
        diagnostic_drain = verify_drain(engine, scheduler, capacity)
        records = join_measurements(timing, traced, forward)
        manifest = dict(
            environment, scenario=case["name"], dataset=split, capture="10.2-experiment",
            family=case["family"], pair=case.get("pair"), side=case.get("side"),
            fixture=options, seed=options["seed"], expected=case.get("expected"),
            workload=workload, workload_sha256=reference["workload_digest"](workload, fixed_intake),
            repetition=repetition, cache_state="cold_after_warmup", initial=initial,
            worker_warmup_repetitions=case.get("worker_warmup_repetitions", 0),
            diagnostic_start=diagnostic_start, diagnostic_initial=diagnostic_initial,
            timing_drain=timed_drain, diagnostic_drain=diagnostic_drain,
            completed_requests=completions, total_calls=len(records),
            timing_workload_seconds=elapsed,
            batchless_calls=[row["step"] for row in records if not row["selected"]],
        )
        payloads.append(gzip.compress(json.dumps(dict(manifest=manifest, records=records)).encode("utf-8")))
    return payloads


@app.function(image=image, gpu="A100-80GB", timeout=900,
              secrets=[modal.Secret.from_name("phase-03-huggingface")])
def capture_on_gpu(name, workload, options):
    import torch
    from vllm import SamplingParams

    sys.path.insert(0, str(REMOTE))
    from timed_workload import diagnostic_pass, time_workload
    from timing_validation import (join_measurements, replay_arrivals, summarize_overhead,
                                   validate_completions, validate_passes)

    reference = runpy.run_path(str(REMOTE / "phase08_capture.py"), run_name="phase08_capture")
    engine, scheduler, runner, manifest = open_reference(reference, name, options)
    capacity = manifest["effective"]["usable_kv_blocks"]
    time_workload(engine, scheduler, workload, SamplingParams, collect=False)
    initial = reset_cache(engine, scheduler, capacity)
    timing, elapsed = time_workload(engine, scheduler, workload, SamplingParams)
    timed_drain = verify_drain(engine, scheduler, capacity)
    completions = validate_completions(workload, timing)
    replay = replay_arrivals(workload, timing)
    diagnostic_start = reset_cache(engine, scheduler, capacity)
    diagnostic_initial, traced, forward = diagnostic_pass(
        engine, scheduler, runner.model, workload, replay, reference["capture_trace"], torch.cuda)
    diagnostic_drain = verify_drain(engine, scheduler, capacity)
    records = join_measurements(timing, traced, forward)

    pairs = []
    for pair_index in range(3):
        order = ("on", "off") if pair_index % 2 == 0 else ("off", "on")
        pair = {"order": order}
        for mode in order:
            pair[f"{mode}_initial"] = reset_cache(engine, scheduler, capacity)
            observed, seconds = time_workload(
                engine, scheduler, workload, SamplingParams, replay=replay, collect=(mode == "on"))
            pair[f"{mode}_seconds"] = seconds
            pair[f"{mode}_drain"] = verify_drain(engine, scheduler, capacity)
            if mode == "on":
                validate_passes(timing, observed)
        pairs.append(pair)

    manifest.update(
        dataset="development", capture="10.1-measurement-check", fixture=options,
        seed=options["seed"],
        workload=workload, workload_sha256=reference["workload_digest"](workload, None),
        cache_state="cold_after_warmup", initial=initial, diagnostic_start=diagnostic_start,
        diagnostic_initial=diagnostic_initial, timing_drain=timed_drain,
        diagnostic_drain=diagnostic_drain, completed_requests=completions,
        total_calls=len(records), batchless_calls=[record["step"] for record in records
                                                   if not record["selected"]],
        timing_workload_seconds=elapsed, overhead=summarize_overhead(pairs),
    )
    return gzip.compress(json.dumps(dict(manifest=manifest, records=records)).encode("utf-8"))


@contextmanager
def staging_directory(parent):
    staged = parent / f".writing-{uuid4().hex}"
    staged.mkdir()
    try:
        yield staged
    finally:
        if staged.exists():
            for file in staged.iterdir():
                file.unlink()
            staged.rmdir()


def write_json(path, value):
    with staging_directory(path.parent) as directory:
        staged = directory / path.name
        staged.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
        staged.replace(path)


def write_run(target, manifest, records):
    manifest["modal_image_id"] = image.object_id
    with staging_directory(target.parent) as staged:
        (staged / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        with (staged / "decisions.jsonl").open("w", encoding="utf-8") as trace:
            for record in records:
                trace.write(json.dumps(record) + "\n")
        staged.rename(target)


def run_measurement_check(destination, cohort_size):
    from development_fixtures import audit_overlap, development_fixture

    failures = []
    for name in ("unrelated", "shared-system"):
        workload, options, groups = development_fixture(name)
        # The full Phase 09 cohort remains available through --cohort-size 1000.
        workload = workload[:cohort_size]
        depths = {group: data["intended_prefix_tokens"] for group, data in options["overlap"].items()}
        options["overlap"] = audit_overlap(workload, groups, depths)
        payload = json.loads(gzip.decompress(capture_on_gpu.remote(name, workload, options)))
        manifest, records = payload["manifest"], payload["records"]
        write_run(destination / name, manifest, records)
        overhead = manifest["overhead"]
        print(f"{name}: {len(records)} calls, median slowdown {overhead['median_slowdown']:.2%}")
        if not overhead["passed"]:
            failures.append(name)
    if failures:
        raise RuntimeError(f"Collector overhead exceeded 2% for {', '.join(failures)}")


def run_experiment_suite(destination, dataset, splits, frozen):
    from grpclib.exceptions import StreamTerminatedError

    from batch_coverage import add_coverage, summarize_coverage, verify_case
    from capture_evidence import compare_pair_timings, validate_capture
    from fixtures_v1 import digest, execution_groups

    cases = splits[dataset]
    expected_runs = {(case["name"], rep) for case in cases
                     for rep in range(1, case["repetitions"] + 1)}
    by_name = {case["name"]: case for case in cases}
    coverage = {kind: defaultdict(dict) for kind in ("continuous", "controlled", "recomputation")}
    pair_timings = defaultdict(lambda: defaultdict(list))
    runs = []

    def record_run(manifest, records, *, saved=False):
        name, rep = manifest["scenario"], manifest["repetition"]
        if type(rep) is not int or (name, rep) not in expected_runs:
            raise ValueError(f"Unexpected or duplicate capture {name}-r{rep}")
        case = by_name[name]
        run = f"{name}-r{rep}"
        validate_capture(dataset, case, manifest, records)
        steps = verify_case(case, records)
        case_digest = digest(case)
        if saved:
            if (manifest["dataset"] != dataset or manifest["definition_sha256"] != case_digest
                    or manifest["scored_steps"] != steps):
                raise ValueError(f"Saved capture {run} does not match the frozen experiment")
        else:
            manifest.update(scored_steps=steps, definition_sha256=case_digest)
            write_run(destination / run, manifest, records)
        expected_runs.remove((name, rep))
        if "pair" in case:
            pair_timings[case["pair"]][case["side"]].append(records[steps[0] - 1]["active_step_seconds"])
        kind = case["family"] if case["family"] in coverage else "controlled"
        add_coverage(coverage[kind], run, records, steps)
        runs.append(dict(run=run, manifest=f"{run}/manifest.json",
                         decisions=f"{run}/decisions.jsonl", scored_steps=len(steps)))
        if kind != "controlled" or rep == case["repetitions"]:
            print(f"{run}: {len(steps)} target calls verified", flush=True)

    for name, rep in sorted(expected_runs):
        target = destination / f"{name}-r{rep}"
        if target.is_dir():
            try:
                manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
                if (manifest["scenario"], manifest["repetition"]) != (name, rep):
                    raise ValueError("Saved capture IDs disagree with directory name")
                with (target / "decisions.jsonl").open(encoding="utf-8") as stream:
                    record_run(manifest, [json.loads(line) for line in stream], saved=True)
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
                rejected = destination / f".rejected-{uuid4().hex}" / target.name
                rejected.parent.mkdir()
                target.rename(rejected)
                print(f"{target.name} will be rerun. Saved invalid capture in {rejected}: {error}", flush=True)

    def submit(group, warmup_cases=()):
        for attempt in range(1, 6):
            try:
                payloads = (capture_experiments.remote(dataset, group, warmup_cases) if warmup_cases
                            else capture_experiments.remote(dataset, group))
                break
            except (RuntimeError, StreamTerminatedError) as error:
                if attempt == 5 or (isinstance(error, RuntimeError) and
                                    not str(error).startswith(GPU_MISMATCH)):
                    raise
                print(f"Retrying capture after {error}", flush=True)
        for compressed in payloads:
            payload = json.loads(gzip.decompress(compressed))
            record_run(payload["manifest"], payload["records"])

    for group in execution_groups(cases):
        maximum = max(case["repetitions"] for case in group)
        short_runs = []
        for repetition in range(1, maximum + 1):
            # Alternate the order of paired sides between repetitions.
            ordered = group if repetition % 2 else reversed(group)
            for case in ordered:
                if (case["name"], repetition) not in expected_runs:
                    continue
                if case["family"] == "continuous":
                    submit([(case, repetition)])
                else:
                    short_runs.append((case, repetition))
        if short_runs:
            warmup_cases = [case for case in group if case.get("worker_warmup_repetitions")]
            submit(short_runs, warmup_cases)
    if expected_runs:
        raise RuntimeError(f"Missing experiment runs: {sorted(expected_runs)}")
    report = {kind: summarize_coverage(samples) for kind, samples in coverage.items()}
    write_json(destination / "manifest.json", dict(dataset=dataset, runs=runs, coverage=report,
                                                   paired_repeatability=compare_pair_timings(pair_timings),
                                                   fixture_definitions_sha256=digest(frozen)))
    for kind, results in report.items():
        print(f"{kind}: " + ", ".join(f"{key}={row['observations']} ({row['distinct_shapes']} shapes)"
                                      for key, row in results.items()), flush=True)
    if any(row["observations"] < 30 for row in report["controlled"].values()):
        raise RuntimeError("Expected at least 30 controlled observations per batch class")


@app.local_entrypoint()
def capture(output_dir: str, dataset: str = "development", cohort_size: int = 0,
            freeze_from: str = "", resume: bool = False):
    sys.path[:0] = [str(ROOT), str(HELPER), str(ROOT / "harness/phase-09-helper")]
    destination = Path(output_dir)
    if cohort_size:
        if dataset != "development" or not 1 <= cohort_size <= 1000 or freeze_from or resume:
            raise ValueError("The 10.1 check takes 1 to 1,000 requests per development cohort")
        destination.mkdir(parents=True, exist_ok=False)
        run_measurement_check(destination, cohort_size)
        return
    if dataset not in ("development", "reserved"):
        raise ValueError("Select development or reserved")

    from fixtures_v1 import cases_for, freeze_definitions

    splits = {split: cases_for(split) for split in ("development", "reserved")}
    frozen = freeze_definitions(splits)
    if dataset == "reserved":
        if not freeze_from or json.loads(Path(freeze_from).read_text(encoding="utf-8")) != frozen:
            raise ValueError("Use --freeze-from with the matching development fixture-definitions.json")
    fixture_index = destination / "fixture-definitions.json"
    if resume:
        existing = json.loads(fixture_index.read_text(encoding="utf-8"))
        if existing != frozen:
            original = freeze_definitions({**splits, "development": cases_for(
                "development", include_followups=False)})
            first_followup = freeze_definitions({**splits, "development": [
                case for case in splits["development"]
                if case.get("pair") not in ("continuation-4", "continuation-4-warmed")
            ]})
            second_followup = freeze_definitions({**splits, "development": [
                case for case in splits["development"] if case.get("pair") != "continuation-4-warmed"
            ]})
            archives = [("fixture-definitions-original.json", original),
                        ("fixture-definitions-followup-1.json", first_followup),
                        ("fixture-definitions-followup-2.json", second_followup)]
            archive = next((name for name, version in archives if existing == version), None)
            if dataset != "development" or archive is None:
                raise ValueError("The existing capture used different fixture definitions")
            write_json(destination / archive, existing)
            write_json(fixture_index, frozen)
    else:
        destination.mkdir(parents=True, exist_ok=False)
        write_json(fixture_index, frozen)
    run_experiment_suite(destination, dataset, splits, frozen)
