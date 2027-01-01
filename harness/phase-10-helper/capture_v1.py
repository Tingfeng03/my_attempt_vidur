"""Verify Phase 10 batch measurement on the pinned V1 reference engine."""

import gzip
import json
from pathlib import Path, PurePosixPath
import runpy
import sys

import modal

REMOTE = PurePosixPath("/root/phase10")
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
    engine, scheduler, runner, manifest = reference["create_reference"](name, True, options)
    effective = manifest["effective"]
    if (effective["speculative_decoding"] or effective["async_scheduling"]
            or engine.engine_core.engine_core.batch_queue is not None):
        raise RuntimeError("Timing requires synchronous steps with a single active batch")
    effective["max_active_batches"] = 1
    capacity = effective["usable_kv_blocks"]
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


@app.local_entrypoint()
def capture(output_dir: str, dataset: str = "development", cohort_size: int = 64):
    if dataset != "development" or not 1 <= cohort_size <= 1000:
        raise ValueError("The 10.1 check takes 1 to 1,000 requests per development cohort")
    sys.path[:0] = [str(ROOT), str(ROOT / "harness/phase-09-helper")]
    from development_fixtures import audit_overlap, development_fixture

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=False)
    failures = []
    for name in ("unrelated", "shared-system"):
        workload, options, groups = development_fixture(name)
        # The full Phase 09 cohort remains available through --cohort-size 1000.
        workload = workload[:cohort_size]
        depths = {group: data["intended_prefix_tokens"] for group, data in options["overlap"].items()}
        options["overlap"] = audit_overlap(workload, groups, depths)
        payload = json.loads(gzip.decompress(capture_on_gpu.remote(name, workload, options)))
        manifest, records = payload["manifest"], payload["records"]
        manifest["modal_image_id"] = image.object_id
        target = destination / name
        target.mkdir()
        (target / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        with (target / "decisions.jsonl").open("w", encoding="utf-8") as trace:
            for record in records:
                trace.write(json.dumps(record) + "\n")
        overhead = manifest["overhead"]
        print(f"{name}: {len(records)} calls, median slowdown {overhead['median_slowdown']:.2%}")
        if not overhead["passed"]:
            failures.append(name)
    if failures:
        raise RuntimeError(f"Collector overhead exceeded 2% for {', '.join(failures)}")
