"""Capture FCFS preemption and recomputation on the pinned vLLM V1 engine on Modal."""

from importlib.metadata import distribution
import json
from pathlib import Path
from platform import python_version
from urllib.parse import unquote

import modal


VLLM_COMMIT = "42172ad18fbc22c89d0063184e4570cc84186e16"
VLLM_VERSION = "0.10.1.dev502+g42172ad18"
VLLM_WHEEL = (
    f"https://wheels.vllm.ai/{VLLM_COMMIT}/"
    "vllm-0.10.1.dev502%2Bg42172ad18-cp38-abi3-manylinux1_x86_64.whl"
)
BASE_IMAGE = (
    "docker.io/vllm/vllm-openai@sha256:"
    "c62343ee72f094ef574ab3af2717d0c60fec5e0808b238f19ac4c0d22fd152f7"
)
MODEL = "meta-llama/Llama-2-7b-hf"
MODEL_REVISION = "01c7f73d771dfac7d292323805ebc428287df4f9"
EXPECTED_GPU = "NVIDIA A100-SXM4-80GB"
HF_SECRET = "phase-03-huggingface"
PROMPT_TOKEN_ID = 7
REQUESTS = {"a": (16, 3), "b": (16, 3)}
ENGINE_OPTIONS = {
    "runner": "generate",
    "dtype": "float16",
    "max_model_len": 32,
    "max_num_batched_tokens": 32,
    "max_num_seqs": 2,
    "block_size": 16,
    "num_gpu_blocks_override": 3,
    "tensor_parallel_size": 1,
    "pipeline_parallel_size": 1,
    "scheduling_policy": "fcfs",
    "enable_prefix_caching": False,
    "enable_chunked_prefill": True,
    "async_scheduling": False,
    "enforce_eager": True,
    "disable_log_stats": True,
}

app = modal.App("phase-07-vllm-v1-pressure")
image = (
    modal.Image.from_registry(BASE_IMAGE)
    .entrypoint([])
    .run_commands(
        'ln -sf "$(command -v python3)" /usr/bin/python',
        f"python -m pip install --no-deps --force-reinstall '{VLLM_WHEEL}'",
    )
    .env({
        "VLLM_USE_V1": "1",
        "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
        "VLLM_ATTENTION_BACKEND": "FLASH_ATTN",
        "VLLM_NO_USAGE_STATS": "1",
    })
)


def snapshot(scheduler):
    cache = scheduler.kv_cache_manager
    return {
        "free_blocks": cache.block_pool.get_num_free_blocks(),
        "running": [request.request_id for request in scheduler.running],
        "waiting": [request.request_id for request in scheduler.waiting],
        "requests": {
            request_id: {
                "status": request.status.name,
                "computed_tokens": request.num_computed_tokens,
                "output_tokens": request.num_output_tokens,
                "blocks": sum(len(group) for group in cache.get_block_ids(request_id)),
            }
            for request_id, request in scheduler.requests.items()
        },
    }


def verify_trace(records, initial):
    # Each row describes arrivals, selection, pressure events, and outputs.
    expected = [
        (["a", "b"], [["a", 16], ["b", 16]], [], [], {}, {"a": 1, "b": 1}, {}, 0),
        ([], [["a", 1]], ["b"], [], {}, {"a": 1}, {}, 0),
        ([], [["a", 1]], [], [], {}, {"a": 1}, {"a": 3}, 2),
        ([], [["b", 17]], [], ["b"], {"b": 16}, {"b": 1}, {}, 0),
        ([], [["b", 1]], [], [], {}, {"b": 1}, {"b": 3}, 2),
    ]
    if len(records) != len(expected):
        raise RuntimeError(f"Expected {len(expected)} scheduler calls, got {len(records)}")
    fields = ("arrivals", "selected", "preempted", "resumed", "recomputed_tokens",
              "emitted", "completed")
    for record, expected_call in zip(records, expected, strict=True):
        step = record["step"]
        for field, value in zip(fields, expected_call[:-1], strict=True):
            if record[field] != value:
                raise RuntimeError(f"Call {step} {field}: expected {value!r}, got {record[field]!r}")
        free_blocks = record["after_step"]["free_blocks"]
        if free_blocks != expected_call[-1]:
            raise RuntimeError(f"Call {step} after_step.free_blocks: "
                               f"expected {expected_call[-1]}, got {free_blocks}")

    preemption = records[1]["after_schedule"]
    expected_victim = {"status": "PREEMPTED", "computed_tokens": 0, "output_tokens": 1, "blocks": 0}
    if (preemption["running"] != ["a"] or preemption["waiting"] != ["b"]
            or preemption["requests"]["b"] != expected_victim):
        raise RuntimeError(f"Unexpected call 2 state after preemption: {preemption}")
    if records[-1]["after_step"] != initial:
        raise RuntimeError("The engine did not return to its initial empty state and KV capacity")


def verify_configuration(manifest):
    expected = {
        "policy": "fcfs",
        "dtype": "torch.float16",
        "max_model_len": 32,
        "max_num_batched_tokens": 32,
        "max_num_seqs": 2,
        "block_size": 16,
        "num_gpu_blocks": 3,
        "usable_kv_blocks": 2,
        "prefix_caching": False,
        "chunked_prefill": True,
        "speculative_decoding": False,
    }
    effective = manifest["effective"]
    for key, value in expected.items():
        if effective[key] != value:
            raise RuntimeError(f"Expected {key}={value!r}, got {effective[key]!r}")
    if manifest["attention_backends"] != ["FLASH_ATTN_VLLM_V1"]:
        raise RuntimeError(f"Unexpected attention backends: {manifest['attention_backends']}")


def observe_pressure(before, after, scheduled, recompute_until):
    """Read queue transitions and count scheduled tokens below the prior progress."""
    # Victims are prepended to waiting in eviction order, reversing their order.
    previously_running = set(before["running"])
    preempted = [
        request_id for request_id in reversed(after["waiting"])
        if request_id in previously_running
        and after["requests"][request_id]["status"] == "PREEMPTED"
    ]
    for request_id in preempted:
        computed = before["requests"][request_id]["computed_tokens"]
        recompute_until[request_id] = max(computed, recompute_until.get(request_id, 0))

    resumed = []
    recomputed = {}
    for request_id, tokens in scheduled.items():
        state = before["requests"][request_id]
        if state["status"] == "PREEMPTED":
            resumed.append(request_id)
        if request_id not in recompute_until:
            continue
        computed = state["computed_tokens"]
        boundary = recompute_until[request_id]
        repeated = min(tokens, max(0, boundary - computed))
        if repeated:
            recomputed[request_id] = repeated
        if computed + tokens >= boundary:
            del recompute_until[request_id]
    return preempted, resumed, recomputed


def capture_trace(engine, scheduler):
    from vllm import SamplingParams

    records = []
    cumulative = {}
    recompute_until = {}
    initial = snapshot(scheduler)
    original_schedule = scheduler.schedule

    def observe_schedule():
        before = snapshot(scheduler)
        result = original_schedule()
        after = snapshot(scheduler)
        preempted, resumed, recomputed = observe_pressure(
            before, after, result.num_scheduled_tokens, recompute_until
        )
        records.append({
            "step": len(records) + 1,
            "selected": [[key, tokens] for key, tokens in result.num_scheduled_tokens.items()],
            "before_schedule": before,
            "after_schedule": after,
            "preempted": preempted,
            "resumed": resumed,
            "recomputed_tokens": recomputed,
        })
        return result

    scheduler.schedule = observe_schedule
    try:
        for step in range(1, 9):
            arrivals = list(REQUESTS) if step == 1 else []
            for request_id in arrivals:
                prompt, output = REQUESTS[request_id]
                engine.add_request(
                    request_id,
                    {"prompt_token_ids": [PROMPT_TOKEN_ID] * prompt},
                    SamplingParams(n=1, temperature=0, max_tokens=output,
                                   ignore_eos=True, detokenize=False),
                )
            outputs = engine.step()
            if len(records) != step:
                raise RuntimeError(f"Expected one scheduler call during engine step {step}")
            emitted = {}
            completed = {}
            for output in outputs:
                request_id = output.request_id
                count = len(output.outputs[0].token_ids)
                delta = count - cumulative.get(request_id, 0)
                if delta not in (0, 1):
                    raise RuntimeError(f"Unexpected output increment for {request_id}: {delta}")
                cumulative[request_id] = count
                if delta:
                    emitted[request_id] = delta
                if output.finished:
                    completed[request_id] = count
            records[-1].update(arrivals=arrivals, emitted=emitted, completed=completed,
                               after_step=snapshot(scheduler))
            if not engine.has_unfinished_requests():
                break
    finally:
        scheduler.schedule = original_schedule
    return initial, records


@app.function(image=image, gpu="A100-80GB", timeout=900,
              secrets=[modal.Secret.from_name(HF_SECRET)])
def run_reference():
    import torch
    import transformers
    import vllm
    from vllm import EngineArgs
    from vllm.v1.engine.llm_engine import LLMEngine

    wheel = distribution("vllm").read_text("direct_url.json")
    installed = json.loads(wheel) if wheel else {}
    if (vllm.__version__ != VLLM_VERSION
            or unquote(installed.get("url", "")) != unquote(VLLM_WHEEL)):
        raise RuntimeError(f"Unexpected vLLM provenance: {vllm.__version__}, {installed}")
    gpu = torch.cuda.get_device_name(0)
    if torch.cuda.device_count() != 1 or gpu != EXPECTED_GPU:
        raise RuntimeError(f"Expected one {EXPECTED_GPU}, got {torch.cuda.device_count()} x {gpu}")

    engine = LLMEngine.from_engine_args(EngineArgs(
        model=MODEL, revision=MODEL_REVISION, tokenizer_revision=MODEL_REVISION,
        **ENGINE_OPTIONS,
    ))
    scheduler = engine.engine_core.engine_core.scheduler
    runner = engine.model_executor.driver_worker.model_runner
    attention_backends = sorted({group.backend.get_name() for groups in runner.attn_groups
                                 for group in groups})
    config = engine.vllm_config
    initial, records = capture_trace(engine, scheduler)
    manifest = {
        "scenario": "pressure",
        "vllm_commit": VLLM_COMMIT,
        "vllm_version": vllm.__version__,
        "wheel": installed,
        "base_image": BASE_IMAGE,
        "engine_class": type(engine).__module__ + "." + type(engine).__name__,
        "gpu": gpu,
        "python": python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "attention_backends": attention_backends,
        "model": MODEL,
        "model_revision": MODEL_REVISION,
        "tokenizer_revision": MODEL_REVISION,
        "engine_options": ENGINE_OPTIONS,
        "effective": {
            "policy": scheduler.policy.value,
            "dtype": str(config.model_config.dtype),
            "max_model_len": scheduler.max_model_len,
            "max_num_batched_tokens": scheduler.max_num_scheduled_tokens,
            "max_num_seqs": scheduler.max_num_running_reqs,
            "block_size": scheduler.block_size,
            "num_gpu_blocks": config.cache_config.num_gpu_blocks,
            "usable_kv_blocks": initial["free_blocks"],
            "prefix_caching": scheduler.kv_cache_manager.enable_caching,
            "chunked_prefill": config.scheduler_config.chunked_prefill_enabled,
            "speculative_decoding": config.speculative_config is not None,
        },
        "prompt_token_id": PROMPT_TOKEN_ID,
        "workload": {key: {"prompt_tokens": prompt, "output_tokens": output}
                     for key, (prompt, output) in REQUESTS.items()},
    }
    return json.dumps({"manifest": manifest, "initial": initial, "records": records})


@app.local_entrypoint()
def main(output_dir: str, scenario: str = "pressure"):
    """Capture and verify the pinned pressure scenario."""
    if scenario != "pressure":
        raise ValueError(f"Unsupported scenario: {scenario}")
    destination = Path(output_dir)
    if destination.exists():
        raise FileExistsError(f"Choose a fresh output directory: {destination}")
    capture = json.loads(run_reference.remote())
    manifest = capture["manifest"]
    records = capture["records"]
    manifest["modal_image_id"] = image.object_id
    destination.mkdir(parents=True)
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n",
                                               encoding="utf-8")
    with (destination / "decisions.jsonl").open("w", encoding="utf-8") as trace:
        for record in records:
            trace.write(json.dumps(record) + "\n")
    verify_configuration(manifest)
    verify_trace(records, capture["initial"])
    print(f"Verified {len(records)} FCFS decisions and wrote {destination}")
