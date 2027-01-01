"""Capture per-step decisions and emitted token IDs from the V1 engine."""

import gzip
from hashlib import sha256
from importlib.metadata import distribution
import json
from pathlib import Path
from platform import python_version
import sys
import time
from urllib.parse import unquote

try:
    import modal
except ModuleNotFoundError as error:
    if error.name != "modal":
        raise
    modal = None


VLLM_COMMIT = "42172ad18fbc22c89d0063184e4570cc84186e16"
VLLM_VERSION = "0.10.1.dev502+g42172ad18"
VLLM_WHEEL = (
    f"https://wheels.vllm.ai/{VLLM_COMMIT}/"
    "vllm-0.10.1.dev502%2Bg42172ad18-cp38-abi3-manylinux1_x86_64.whl"
)
BASE_IMAGE = "docker.io/vllm/vllm-openai@sha256:c62343ee72f094ef574ab3af2717d0c60fec5e0808b238f19ac4c0d22fd152f7"
MODEL = "meta-llama/Llama-2-7b-hf"
MODEL_REVISION = "01c7f73d771dfac7d292323805ebc428287df4f9"
EXPECTED_GPU = "NVIDIA A100-SXM4-80GB"
SEED = 8


def build_workload(scenario):
    from simulator.prefix_fixtures import generate_prefix_fixture

    def row(request_id, prompt_tokens, output_tokens=1):
        return dict(request_id=request_id, prompt_tokens=prompt_tokens,
                    output_tokens=output_tokens, arrival_seconds=0.0)

    def pair(start, length, second_outputs=1):
        return generate_prefix_fixture(
            [row(start, length), row(start + 1, length, second_outputs)],
            "long_prefix", seed=SEED + start, identical_pair=(start, start + 1),
        )

    if scenario == "prefix":
        workload = pair(0, 33)
        for start, length in ((2, 63), (4, 64), (6, 65)):
            workload.extend(pair(start, length))
        for start, kind in ((8, "unrelated"), (10, "shared_system"), (12, "long_prefix")):
            workload.extend(generate_prefix_fixture(
                [row(start, 49), row(start + 1, 49)], kind, seed=SEED + start,
            ))
        return workload, [2] + [1] * (len(workload) - 2)
    if scenario == "sharing":
        first, second = pair(0, 33, second_outputs=3)
        same_prompt = dict(prompt_token_ids=first["prompt_token_ids"])
        evictor, = generate_prefix_fixture([row(3, 96)], "unrelated", seed=SEED + 3)
        return [first, second, dict(row(2, 33), **same_prompt), evictor,
                dict(row(4, 33), **same_prompt)], [2, 1, 1, 1]
    raise ValueError(f"Unsupported scenario: {scenario}")


def workload_digest(workload, enqueue_groups):
    payload = json.dumps([workload, enqueue_groups], sort_keys=True, separators=(",", ":"))
    return sha256(payload.encode("utf-8")).hexdigest()


def snapshot(scheduler, *, include_free_order=False):
    cache = scheduler.kv_cache_manager
    state = {
        "free_blocks": cache.block_pool.get_num_free_blocks(),
        "running": [request.request_id for request in scheduler.running],
        "waiting": [request.request_id for request in scheduler.waiting],
        "requests": {
            request_id: {
                "status": request.status.name,
                "computed_tokens": request.num_computed_tokens,
                "output_tokens": request.num_output_tokens,
                "block_ids": [list(group) for group in cache.get_block_ids(request_id)],
            }
            for request_id, request in scheduler.requests.items()
        },
    }
    if include_free_order:
        state["free_order"] = [
            block.block_id for block in cache.block_pool.free_block_queue.get_all_free_blocks()
        ]
    return state


def capture_trace(engine, scheduler, workload, *, enqueue_groups=None, include_free_order=False,
                  arrivals_by_call=None, observe_transitions=False, replay_steps=None):
    """Capture an arrival-ordered workload with explicit prompt token IDs."""
    from vllm import SamplingParams

    if enqueue_groups is not None and (
        any(size <= 0 for size in enqueue_groups) or sum(enqueue_groups) != len(workload)
    ):
        raise ValueError("Enqueue groups must partition the workload into nonempty groups")
    seen = set()
    for row in workload:
        request_id = str(row["request_id"])
        if request_id in seen:
            raise ValueError(f"Duplicate request ID {request_id}")
        seen.add(request_id)
        if len(row["prompt_token_ids"]) != row["prompt_tokens"]:
            raise ValueError(f"Prompt token count mismatch for request {row['request_id']}")

    records = []
    cumulative_outputs = {}

    def read_state():
        return snapshot(scheduler, include_free_order=include_free_order)

    initial = read_state()
    original_schedule = scheduler.schedule
    cache = scheduler.kv_cache_manager
    pool = cache.block_pool
    release = cache.free if observe_transitions else None
    evict = pool._maybe_evict_cached_block if observe_transitions else None
    transitions = None

    def observe_release(request):
        if transitions is None:
            return release(request)
        blocks = [block for group in cache.get_block_ids(request.request_id) for block in group]
        before = [pool.blocks[block].ref_cnt for block in blocks]
        survivor_tables = {
            r.request_id: [list(group) for group in cache.get_block_ids(r.request_id)]
            for r in scheduler.running
        }
        result = release(request)
        transitions["releases"].append(dict(
            victim=request.request_id, blocks=blocks, before=before,
            after=[pool.blocks[block].ref_cnt for block in blocks],
            free_order=read_state()["free_order"], survivor_tables=survivor_tables,
        ))
        return result

    def observe_eviction(block):
        evicted = evict(block)
        if evicted and transitions is not None:
            transitions["evictions"].append(block.block_id)
        return evicted

    def observe_schedule():
        nonlocal transitions
        before = read_state()
        if observe_transitions:
            transitions = dict(releases=[], evictions=[])
        try:
            result = original_schedule()
        finally:
            observed, transitions = transitions, None
        records.append({
            "step": len(records) + 1,
            "selected": [[key, count] for key, count in result.num_scheduled_tokens.items()],
            "before_schedule": before,
            "after_schedule": read_state(),
        })
        if observed is not None:
            records[-1].update(observed)
        return result

    scheduler.schedule = observe_schedule
    if observe_transitions:
        cache.free = observe_release
        pool._maybe_evict_cached_block = observe_eviction
    try:
        started = time.perf_counter()
        cursor = 0
        groups = iter(enqueue_groups or ())
        while cursor < len(workload) or engine.has_unfinished_requests():
            elapsed = time.perf_counter() - started
            if arrivals_by_call is not None:
                limit = cursor + arrivals_by_call.get(len(records) + 1, 0)
            elif enqueue_groups is not None:
                limit = cursor if engine.has_unfinished_requests() else cursor + next(groups)
            elif not engine.has_unfinished_requests() and cursor < len(workload):
                delay = workload[cursor]["arrival_seconds"] - elapsed
                if delay > 0:
                    time.sleep(delay)
                    continue

            arrivals = []
            while cursor < len(workload):
                row = workload[cursor]
                if enqueue_groups is not None or arrivals_by_call is not None:
                    if cursor >= limit:
                        break
                elif row["arrival_seconds"] > elapsed:
                    break
                request_id = str(row["request_id"])
                engine.add_request(
                    request_id,
                    {"prompt_token_ids": list(row["prompt_token_ids"])},
                    SamplingParams(n=1, temperature=0, max_tokens=row["output_tokens"],
                                   ignore_eos=True, detokenize=False),
                )
                arrivals.append(request_id)
                cursor += 1

            step = len(records) + 1
            if replay_steps is not None and step > replay_steps:
                raise RuntimeError(f"Diagnostic replay exceeded {replay_steps} timed calls")
            outputs = engine.step()
            if len(records) != step:
                raise RuntimeError(f"Expected one scheduler call during engine step {step}")

            emitted = {}
            emitted_token_ids = {}
            completed = {}
            for output in outputs:
                request_id = output.request_id
                token_ids = output.outputs[0].token_ids
                count = len(token_ids)
                previous = cumulative_outputs.get(request_id, ())
                delta = count - len(previous)
                if delta not in (0, 1):
                    raise RuntimeError(f"Unexpected output increment for {request_id}: {delta}")
                if tuple(token_ids[:len(previous)]) != previous:
                    raise RuntimeError(f"Output history changed for {request_id}")
                cumulative_outputs[request_id] = tuple(token_ids)
                if delta:
                    emitted[request_id] = delta
                    emitted_token_ids[request_id] = token_ids[-1]
                if output.finished:
                    completed[request_id] = count

            records[-1].update(
                arrivals=arrivals,
                emitted=emitted,
                emitted_token_ids=emitted_token_ids,
                completed=completed,
                after_step=read_state(),
            )
            if replay_steps is None and not any((records[-1]["selected"], emitted, completed,
                                                records[-1].get("releases"))):
                raise RuntimeError(f"Engine made no scheduling progress on call {step}")
    finally:
        scheduler.schedule = original_schedule
        if observe_transitions:
            cache.free = release
            pool._maybe_evict_cached_block = evict

    return initial, records


def create_reference(scenario, prefix_caching, fixture=None):
    import torch
    import transformers
    import vllm
    from vllm import EngineArgs
    from vllm.v1.engine.llm_engine import LLMEngine

    wheel = distribution("vllm").read_text("direct_url.json")
    installed = json.loads(wheel) if wheel else {}
    if vllm.__version__ != VLLM_VERSION or unquote(installed.get("url", "")) != unquote(VLLM_WHEEL):
        raise RuntimeError(f"Unexpected vLLM provenance: {vllm.__version__}, {installed}")
    gpu = torch.cuda.get_device_name(0)
    if torch.cuda.device_count() != 1 or gpu != EXPECTED_GPU:
        raise RuntimeError(f"Expected one {EXPECTED_GPU}, got {torch.cuda.device_count()} x {gpu}")

    usable_blocks = 6 if scenario == "sharing" else 16
    options = dict(
        runner="generate", dtype="float16", max_model_len=112,
        max_num_batched_tokens=96 if scenario == "sharing" else 64,
        max_num_seqs=2, block_size=16, num_gpu_blocks_override=usable_blocks + 1,
        tensor_parallel_size=1, pipeline_parallel_size=1, scheduling_policy="fcfs",
        enable_prefix_caching=prefix_caching, enable_chunked_prefill=True,
        async_scheduling=False, enforce_eager=True, disable_log_stats=True,
    )
    if fixture is not None:
        usable_blocks = fixture["capacity"]
        if usable_blocks is None:
            del options["num_gpu_blocks_override"]
        else:
            options["num_gpu_blocks_override"] = usable_blocks + 1
        options.update(max_num_batched_tokens=fixture["budget"], max_num_seqs=fixture["slots"],
                       max_model_len=fixture["max_model_len"])
    engine = LLMEngine.from_engine_args(EngineArgs(
        model=MODEL, revision=MODEL_REVISION, tokenizer_revision=MODEL_REVISION, **options,
    ))
    scheduler = engine.engine_core.engine_core.scheduler
    runner = engine.model_executor.driver_worker.model_runner
    backends = sorted({group.backend.get_name() for groups in runner.attn_groups for group in groups})
    config = engine.vllm_config
    if backends != ["FLASH_ATTN_VLLM_V1"] or scheduler.kv_cache_manager.enable_caching != prefix_caching:
        raise RuntimeError(f"Unexpected reference backend or APC setting: {backends}, {prefix_caching}")

    if usable_blocks is None:
        usable_blocks = config.cache_config.num_gpu_blocks - 1
    manifest = dict(
        scenario=scenario, vllm_commit=VLLM_COMMIT, vllm_version=vllm.__version__,
        wheel=installed, base_image=BASE_IMAGE, gpu=gpu, python=python_version(),
        torch=torch.__version__, cuda=torch.version.cuda, transformers=transformers.__version__,
        attention_backends=backends, model=MODEL, model_revision=MODEL_REVISION,
        tokenizer_revision=MODEL_REVISION, engine_options=options, seed=SEED,
        effective=dict(policy=scheduler.policy.value, dtype=str(config.model_config.dtype),
                       block_size=scheduler.block_size, max_model_len=scheduler.max_model_len,
                       max_num_batched_tokens=scheduler.max_num_scheduled_tokens,
                       max_num_seqs=scheduler.max_num_running_reqs,
                       num_gpu_blocks=config.cache_config.num_gpu_blocks,
                       usable_kv_blocks=usable_blocks, prefix_caching=prefix_caching,
                       chunked_prefill=config.scheduler_config.chunked_prefill_enabled,
                       speculative_decoding=config.speculative_config is not None,
                       async_scheduling=config.scheduler_config.async_scheduling),
    )
    return engine, scheduler, runner, manifest


def run_reference(scenario, workload, enqueue_groups, prefix_caching, fixture=None):
    engine, scheduler, _, manifest = create_reference(scenario, prefix_caching, fixture)
    warmup = [dict(request_id="warmup", arrival_seconds=0.0, prompt_tokens=17,
                   output_tokens=1, prompt_token_ids=[7] * 17)]
    capture_trace(engine, scheduler, warmup, enqueue_groups=[1])
    if prefix_caching and not scheduler.reset_prefix_cache():
        raise RuntimeError("Failed to reset the prefix cache after warm-up")
    initial, records = capture_trace(
        engine, scheduler, workload, enqueue_groups=enqueue_groups, include_free_order=True,
        arrivals_by_call=None if fixture is None else fixture["arrivals"],
        observe_transitions=fixture is not None,
    )
    if (initial["free_blocks"] != manifest["effective"]["usable_kv_blocks"]
            or initial["requests"] or engine.has_unfinished_requests()):
        raise RuntimeError("Unexpected reference capacity or unfinished requests")
    manifest.update(workload=workload, enqueue_groups=enqueue_groups,
                    workload_sha256=workload_digest(workload, enqueue_groups),
                    initial=initial, cache_state="cold_after_warmup")
    if fixture is not None:
        manifest["seed"] = fixture["seed"]
        manifest["fixture"] = fixture
        manifest["actual_enqueue_groups"] = [record["arrivals"] for record in records]
    return gzip.compress(json.dumps(dict(manifest=manifest, records=records)).encode("utf-8"))


def capture_pair(output_dir: str, scenario: str = "prefix"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    workload, groups = build_workload(scenario)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=False)
    for name, enabled in (("apc-on", True), ("apc-off", False)):
        payload = json.loads(gzip.decompress(reference_worker.remote(scenario, workload, groups, enabled)))
        manifest, records = payload["manifest"], payload["records"]
        manifest["modal_image_id"] = image.object_id
        target = destination / name
        target.mkdir()
        (target / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        with (target / "decisions.jsonl").open("w", encoding="utf-8") as trace:
            for record in records:
                trace.write(json.dumps(record) + "\n")
        print(f"Wrote {len(records)} reference decisions to {target}")


if modal is not None and __name__ != "phase08_capture":
    app = modal.App("phase-08-vllm-v1-prefix-caching")
    image = (
        modal.Image.from_registry(BASE_IMAGE).entrypoint([]).run_commands(
            'ln -sf "$(command -v python3)" /usr/bin/python',
            f"python -m pip install --no-deps --force-reinstall '{VLLM_WHEEL}'",
        ).env({
            "VLLM_USE_V1": "1", "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
            "VLLM_ATTENTION_BACKEND": "FLASH_ATTN", "VLLM_NO_USAGE_STATS": "1",
        })
    )
    reference_worker = app.function(image=image, gpu="A100-80GB", timeout=900,
                                    secrets=[modal.Secret.from_name("phase-03-huggingface")])(run_reference)
    main = app.local_entrypoint()(capture_pair)
