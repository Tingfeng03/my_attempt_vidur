"""Capture Phase 03 vLLM scheduling for the smoke or a reference CSV."""

from array import array
import csv
from gzip import compress, decompress
from hashlib import sha256
from itertools import chain
import json
import math
import os
from pathlib import Path
from platform import python_version
from tempfile import TemporaryDirectory
from time import perf_counter, sleep
from statistics import median

import modal

app = modal.App("phase-03-smoke")

IMAGE = (
    "docker.io/vllm/vllm-openai@sha256:"
    "55a88146a4da0b6e193431b5b1d3492dfd7bebdc16919df4d031273e85a6157c"
)
MODEL = "meta-llama/Llama-2-7b-hf"
MODEL_REVISION = "01c7f73d771dfac7d292323805ebc428287df4f9"
VLLM_VERSION = "0.6.4.post1"
HF_SECRET = "phase-03-huggingface"

image = (
    modal.Image.from_registry(IMAGE)
    .entrypoint([])
    .run_commands(
        'ln -sf "$(command -v python3)" /usr/bin/python',
        "python --version",
        "python -m pip --version",
    )
    .env({"VLLM_ATTENTION_BACKEND": "FLASH_ATTN", "VLLM_NO_USAGE_STATS": "1"})
)

REQUESTS = [
    {"request_id": "smoke-a", "arrival_seconds": 0, "prompt_tokens": 16, "output_tokens": 2},
    {"request_id": "smoke-b", "arrival_seconds": 0, "prompt_tokens": 32, "output_tokens": 1},
]
PROMPT_TOKEN_ID = 7
ENGINE_OPTIONS = {
    "task": "generate",
    "dtype": "float16",
    "max_model_len": 4096,
    "max_num_batched_tokens": 4096,
    "max_num_seqs": 128,
    "block_size": 16,
    "tensor_parallel_size": 1,
    "pipeline_parallel_size": 1,
    "num_scheduler_steps": 1,
    "scheduling_policy": "fcfs",
    "preemption_mode": "recompute",
    "swap_space": 0,
    "enable_prefix_caching": False,
    "enable_chunked_prefill": False,
    "disable_async_output_proc": True,
    "enforce_eager": True,
    "disable_log_stats": True,
}


def read_workload(path: Path):
    source = path.read_bytes()
    rows = csv.DictReader(source.decode("utf-8").splitlines())
    fields = ["request_id", "arrival_seconds", "prompt_tokens", "output_tokens"]
    if rows.fieldnames != fields:
        raise ValueError(f"{path}: expected CSV columns {fields}")

    requests = []
    request_ids = set()
    for row in rows:
        try:
            if None in row:
                raise ValueError("too many columns")
            request_id = str(int(row["request_id"]))
            arrival = float(row["arrival_seconds"])
            prompt = int(row["prompt_tokens"])
            output = int(row["output_tokens"])
            if request_id in request_ids:
                raise ValueError(f"duplicate request ID {request_id}")
            if not math.isfinite(arrival) or arrival < 0:
                raise ValueError("arrival offset must be finite and nonnegative")
            if min(prompt, output) <= 0 or prompt + output > ENGINE_OPTIONS["max_model_len"]:
                raise ValueError("positive prompt and output lengths must fit the context limit")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{path}:{rows.line_num}: {exc}") from exc
        request_ids.add(request_id)
        requests.append(dict(zip(fields, (request_id, arrival, prompt, output))))
    if not requests:
        raise ValueError(f"{path}: workload is empty")
    return requests, sha256(source).hexdigest()


def build_dummy_engine(model_dir: str):
    from transformers import LlamaConfig
    from vllm import EngineArgs, LLMEngine

    LlamaConfig(
        architectures=["LlamaForCausalLM"],
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=ENGINE_OPTIONS["max_model_len"],
    ).save_pretrained(model_dir)
    return LLMEngine.from_engine_args(EngineArgs(
        model=model_dir,
        load_format="dummy",
        skip_tokenizer_init=True,
        num_gpu_blocks_override=256,
        gpu_memory_utilization=0.35,
        **ENGINE_OPTIONS,
    ))


def capture_workload(engine, requests, *, arrival_groups=None):
    from vllm import SamplingParams

    scheduler = engine.scheduler[0]
    cache = scheduler.block_manager
    start_free_blocks = cache.get_num_free_gpu_blocks()
    original_enqueue = scheduler.add_seq_group
    original_preempt = scheduler._preempt_by_recompute
    original_schedule = scheduler.schedule
    arrivals = []
    preempted = []
    records = []
    # Python's stable sort preserves CSV order within each arrival cohort.
    pending = iter(sorted(requests, key=lambda request: request["arrival_seconds"])
                   if arrival_groups is None else ())
    next_request = next(pending, None)
    start = perf_counter()

    def snapshot():
        return {
            "free_blocks": cache.get_num_free_gpu_blocks(),
            "blocks_by_request": {
                group.request_id: len(cache.get_block_table(sequence))
                for group in chain(scheduler.running, scheduler.waiting)
                for sequence in group.get_seqs()
                if sequence.seq_id in cache.block_tables
            },
        }

    def observe_enqueue(group):
        original_enqueue(group)
        arrivals.append({"request_id": group.request_id, "seconds": perf_counter() - start})

    def observe_preempt(group):
        original_preempt(group)
        preempted.append(group.request_id)

    def observe_schedule():
        preempted.clear()
        result = original_schedule()
        records.append({
            "step": len(records) + 1,
            "arrivals": arrivals.copy(),
            "selected": [
                {"request_id": item.seq_group.request_id, "scheduled_tokens": item.token_chunk_size}
                for item in result[1].scheduled_seq_groups
            ],
            "preempted_ids": preempted.copy(),
            "after_schedule": snapshot(),
        })
        arrivals.clear()
        return result

    scheduler.add_seq_group = observe_enqueue
    scheduler._preempt_by_recompute = observe_preempt
    scheduler.schedule = observe_schedule
    try:
        def enqueue(request):
            engine.add_request(
                request["request_id"],
                {"prompt_token_ids": [PROMPT_TOKEN_ID] * request["prompt_tokens"]},
                SamplingParams(n=1, temperature=0, max_tokens=request["output_tokens"],
                               ignore_eos=True, detokenize=False),
            )

        by_id = {request["request_id"]: request for request in requests}
        while (next_request is not None or engine.has_unfinished_requests()
               or (arrival_groups is not None and len(records) < len(arrival_groups))):
            if arrival_groups is not None:
                if len(records) >= len(arrival_groups):
                    raise RuntimeError("Diagnostic replay outlasted its timed run")
                for request_id in arrival_groups[len(records)]:
                    enqueue(by_id[request_id])
            while next_request is not None and next_request["arrival_seconds"] <= perf_counter() - start:
                enqueue(next_request)
                next_request = next(pending, None)
            if not engine.has_unfinished_requests():
                if arrival_groups is not None:
                    raise RuntimeError("Diagnostic replay had no work at a timed step")
                if next_request is None:
                    break
                sleep(max(0.0, next_request["arrival_seconds"] - (perf_counter() - start)))
                continue
            step = len(records) + 1
            step_started = perf_counter() - start
            outputs = engine.step()
            step_finished = perf_counter() - start
            if len(records) != step:
                raise RuntimeError(f"Expected one scheduler call during engine step {step}")
            records[-1].update({
                "step_started_seconds": step_started,
                "step_finished_seconds": step_finished,
                "after_step": snapshot(),
                "completed": [
                    {"request_id": output.request_id, "output_tokens": len(output.outputs[0].token_ids)}
                    for output in outputs
                    if output.finished
                ],
            })
            record = records[-1]
            if arrival_groups is not None:
                record["outputs"] = [(output.request_id, len(output.outputs[0].token_ids),
                                      output.finished) for output in outputs]
            if not (record["selected"] or record["preempted_ids"] or record["completed"]):
                raise RuntimeError(f"The reference engine stalled at scheduler step {step}")
    finally:
        scheduler.add_seq_group = original_enqueue
        scheduler._preempt_by_recompute = original_preempt
        scheduler.schedule = original_schedule

    completed = [item for record in records for item in record["completed"]]
    expected = {request["request_id"]: request["output_tokens"] for request in requests}
    observed = {item["request_id"]: item["output_tokens"] for item in completed}
    if len(completed) != len(expected) or observed != expected:
        raise RuntimeError(f"Expected {len(expected)} matching completions, observed {len(completed)}")
    final = records[-1]["after_step"]
    if final["free_blocks"] != start_free_blocks or final["blocks_by_request"]:
        raise RuntimeError(f"Workload did not release all KV blocks: {final}")
    return start_free_blocks, records


@app.function(image=image, gpu="A100-80GB", timeout=300)
def run_smoke(reference: bool, requests, csv_digest: str | None, block_override: int | None):
    import torch
    import transformers
    import vllm
    from vllm import EngineArgs, LLMEngine

    if vllm.__version__ != VLLM_VERSION:
        raise RuntimeError(f"Expected vLLM {VLLM_VERSION}, got {vllm.__version__}")

    if reference:
        if not os.environ.get("HF_TOKEN"):
            raise RuntimeError(f"The Modal secret {HF_SECRET!r} must provide HF_TOKEN")
        engine = LLMEngine.from_engine_args(EngineArgs(
            model=MODEL,
            revision=MODEL_REVISION,
            tokenizer_revision=MODEL_REVISION,
            num_gpu_blocks_override=block_override,
            **ENGINE_OPTIONS,
        ))
        start_free_blocks, records = capture_workload(engine, requests)
    else:
        with TemporaryDirectory() as model_dir:
            engine = build_dummy_engine(model_dir)
            start_free_blocks, records = capture_workload(engine, requests)
        if start_free_blocks != 256:
            raise RuntimeError(f"Expected 256 starting blocks, got {start_free_blocks}")

    if csv_digest is None and records[-1]["after_schedule"]["blocks_by_request"].get("smoke-a") != 2:
        raise RuntimeError("Expected smoke-a to hold two blocks before its final decode")

    manifest = {
        "mode": "reference" if reference else "synthetic",
        "image": IMAGE,
        "gpu": torch.cuda.get_device_name(0),
        "python": python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "vllm": vllm.__version__,
        "model": MODEL if reference else "one-layer dummy Llama",
        "model_revision": MODEL_REVISION if reference else None,
        "tokenizer_revision": MODEL_REVISION if reference else None,
        "attention_backend": engine.model_executor.driver_worker.model_runner.attn_backend.get_name(),
        "engine_options": ENGINE_OPTIONS,
        "gpu_memory_utilization": engine.cache_config.gpu_memory_utilization,
        "num_gpu_blocks_override": engine.cache_config.num_gpu_blocks_override,
        "starting_free_blocks": start_free_blocks,
        "workload": requests,
        "workload_sha256": csv_digest or sha256(json.dumps(requests, sort_keys=True).encode()).hexdigest(),
        "workload_hash_source": "csv" if csv_digest else "canonical-json",
        "prompt_token_id": PROMPT_TOKEN_ID,
    }
    # Convert to plain text before returning across the GPU/CLI boundary.
    manifest_json = json.dumps(manifest, indent=2) + "\n"
    decisions_jsonl = "".join(json.dumps(record) + "\n" for record in records)
    return manifest_json, compress(decisions_jsonl.encode("utf-8"))


@app.local_entrypoint()
def main(reference: bool = False, output_dir: str = "", workload_csv: str = "",
         block_override: int = 0, phase_04_series: bool = False,
         development_csv: str = "", freeze: str = "", expected_gpu: str = ""):
    """Run the two-request smoke or capture a paced CSV workload on the pinned model."""
    if phase_04_series:
        if not all((development_csv, workload_csv, output_dir)) or block_override:
            raise ValueError("Phase 04 requires both CSVs, an output directory, and standard capacity")
        phase_04(development_csv, workload_csv, output_dir, freeze, expected_gpu)
        return
    if expected_gpu:
        raise ValueError("--expected-gpu requires --phase-04-series")
    destination = Path(output_dir) if output_dir else None
    if destination is not None and destination.exists():
        raise FileExistsError(f"Choose a new output directory: {destination}")
    if (workload_csv or block_override) and not reference:
        raise ValueError("Use --reference with --workload-csv or --block-override")
    if block_override and block_override < math.ceil(ENGINE_OPTIONS["max_model_len"] / ENGINE_OPTIONS["block_size"]):
        raise ValueError("The block override must accommodate the configured context limit")
    requests, csv_digest = read_workload(Path(workload_csv)) if workload_csv else (REQUESTS, None)

    function = run_smoke
    if reference:
        function = run_smoke.with_options(secrets=[modal.Secret.from_name(HF_SECRET)])
    manifest_json, compressed_trace = function.remote(reference, requests, csv_digest, block_override or None)
    decisions_jsonl = decompress(compressed_trace).decode("utf-8")

    if destination is None:
        print(manifest_json, end="")
        print(decisions_jsonl, end="")
    else:
        destination.mkdir(parents=True)
        (destination / "manifest.json").write_text(manifest_json, encoding="utf-8")
        (destination / "decisions.jsonl").write_text(decisions_jsonl, encoding="utf-8")
        print(f"Wrote vLLM capture to {destination}")


def time_workload(engine, requests, *, collect=True, paced=True):
    """Drive the same engine loop with optional scalar timing observations."""
    from vllm import SamplingParams

    scheduler = engine.scheduler[0]
    original_enqueue = scheduler.add_seq_group
    cache = scheduler.block_manager
    capacity = cache.get_num_free_gpu_blocks()
    arrival_ids, arrival_offsets = [], array("d")
    step_arrivals, step_output_ends = array("I"), array("I")
    step_starts, step_ends = array("d"), array("d")
    output_ids, cumulative_counts, finished_flags = [], array("I"), array("B")
    pending = iter(sorted(requests, key=lambda request: request["arrival_seconds"]))
    next_request = next(pending, None)

    def observe_enqueue(group):
        original_enqueue(group)
        offset = perf_counter() - start
        arrival_ids.append(group.request_id)
        arrival_offsets.append(offset)

    if collect:
        scheduler.add_seq_group = observe_enqueue
    start = perf_counter()
    try:
        while next_request is not None or engine.has_unfinished_requests():
            while next_request is not None and (
                not paced or next_request["arrival_seconds"] <= perf_counter() - start
            ):
                engine.add_request(
                    next_request["request_id"],
                    {"prompt_token_ids": [PROMPT_TOKEN_ID] * next_request["prompt_tokens"]},
                    SamplingParams(n=1, temperature=0, ignore_eos=True, detokenize=False,
                                   max_tokens=next_request["output_tokens"]),
                )
                next_request = next(pending, None)
            if not engine.has_unfinished_requests():
                if next_request is not None:
                    sleep(max(0.0, next_request["arrival_seconds"] - (perf_counter() - start)))
                continue
            if collect:
                started = perf_counter() - start
                outputs = engine.step()
                finished = perf_counter() - start
                for output in outputs:
                    output_ids.append(output.request_id)
                    cumulative_counts.append(len(output.outputs[0].token_ids))
                    finished_flags.append(output.finished)
                step_arrivals.append(len(arrival_ids))
                step_starts.append(started)
                step_ends.append(finished)
                step_output_ends.append(len(output_ids))
            else:
                engine.step()
        elapsed = perf_counter() - start
    finally:
        scheduler.add_seq_group = original_enqueue
    if cache.get_num_free_gpu_blocks() != capacity or cache.block_tables:
        raise RuntimeError("Timed engine did not release its KV cache")
    steps = []
    previous = 0
    for arrival_count, started, finished, stop in zip(
        step_arrivals, step_starts, step_ends, step_output_ends, strict=True,
    ):
        outputs = [(output_ids[index], cumulative_counts[index], bool(finished_flags[index]))
                   for index in range(previous, stop)]
        steps.append((arrival_count, started, finished, outputs))
        previous = stop
    return {"arrivals": list(zip(arrival_ids, arrival_offsets, strict=True)),
            "steps": steps, "elapsed": elapsed}


def profile_replay(engine, requests, timed, *, profile):
    import torch

    arrivals = timed["arrivals"]
    groups = []
    previous = 0
    for stop, _, _, _ in timed["steps"]:
        groups.append([request_id for request_id, _ in arrivals[previous:stop]])
        previous = stop
    if previous != len(arrivals):
        raise RuntimeError("Timing capture has arrivals after its final step")
    events = []

    def before_forward(*_):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        events.append((start, end))

    def after_forward(*_):
        events[-1][1].record()

    hooks = []
    if profile:
        model = engine.model_executor.driver_worker.model_runner.model
        hooks = [model.register_forward_pre_hook(before_forward),
                 model.register_forward_hook(after_forward)]
    try:
        _, records = capture_workload(engine, requests, arrival_groups=groups)
    finally:
        for hook in hooks:
            hook.remove()
    if len(records) != len(timed["steps"]):
        raise RuntimeError("Timed and diagnostic step counts differ")
    selected = []
    for record, (_, _, _, outputs) in zip(records, timed["steps"]):
        if sorted(record["outputs"]) != sorted(outputs):
            raise RuntimeError(f"Diagnostic output diverged at step {record['step']}")
        if record["selected"]:
            selected.append(record)
    if profile:
        torch.cuda.synchronize()
        if len(events) != len(selected):
            raise RuntimeError("Expected one GPU forward per nonempty batch")
        for record, (start, end) in zip(selected, events):
            record["forward_seconds"] = start.elapsed_time(end) / 1000
    return records


@app.function(image=image, gpu="A100-80GB", timeout=1200)
def run_phase_04(development, requests, digest, profile, expected_gpu=""):
    import torch
    import transformers
    import vllm
    from vllm import EngineArgs, LLMEngine

    if vllm.__version__ != VLLM_VERSION:
        raise RuntimeError(f"Expected vLLM {VLLM_VERSION}, got {vllm.__version__}")
    gpu = torch.cuda.get_device_name(0)
    if expected_gpu and gpu != expected_gpu:
        raise RuntimeError(f"Expected GPU {expected_gpu!r}, got {gpu!r}")
    engine = LLMEngine.from_engine_args(EngineArgs(
        model=MODEL, revision=MODEL_REVISION, tokenizer_revision=MODEL_REVISION,
        **ENGINE_OPTIONS,
    ))
    capacity = engine.scheduler[0].block_manager.get_num_free_gpu_blocks()
    time_workload(engine, development, collect=False)
    cohorts = [development[index:index + 25] for index in range(0, 100, 25)]
    probe = []
    for modes in ((False, True), (True, False), (False, True)):
        pair = {}
        for collect in modes:
            pair["on" if collect else "off"] = sum(
                time_workload(engine, cohort, collect=collect, paced=False)["elapsed"]
                for cohort in cohorts
            )
        probe.append(pair)
    slowdown = median(pair["on"] / pair["off"] - 1 for pair in probe)
    if slowdown > 0.02:
        raise RuntimeError(f"Collector median slowdown {slowdown:.2%} exceeds 2%: {probe}")
    print(f"Collector median slowdown: {slowdown:.2%}", flush=True)
    manifest = {
        "mode": "reference", "workload_hash_source": "csv", "workload_sha256": digest,
        "image": IMAGE, "model": MODEL, "model_revision": MODEL_REVISION,
        "tokenizer_revision": MODEL_REVISION, "vllm": vllm.__version__,
        "gpu": gpu, "torch": torch.__version__,
        "cuda": torch.version.cuda, "python": python_version(),
        "transformers": transformers.__version__, "engine_options": ENGINE_OPTIONS,
        "attention_backend": engine.model_executor.driver_worker.model_runner.attn_backend.get_name(),
        "starting_free_blocks": capacity, "prompt_token_id": PROMPT_TOKEN_ID,
        "collector_probe": probe, "collector_median_slowdown": slowdown,
        "collector_format": "flat-buffers",
        "capture_kind": "development" if profile else "held-out",
    }
    timed_runs = []
    for index in range(1, 4):
        timed_runs.append(time_workload(engine, requests))
        print(f"Completed lightweight timing run {index}/3", flush=True)
    runs = []
    for index, timed in enumerate(timed_runs, start=1):
        decisions = profile_replay(engine, requests, timed, profile=profile)
        runs.append({"timing": timed, "decisions": decisions})
        print(f"Matched diagnostic run {index}/3", flush=True)
    return compress(json.dumps({"manifest": manifest, "runs": runs}).encode("utf-8"))


def phase_04(development_csv: str, workload_csv: str, output_dir: str, freeze: str = "",
             expected_gpu: str = ""):
    """Capture one three-run Phase 04 series."""
    destination = Path(output_dir)
    if destination.exists():
        raise FileExistsError(f"Choose a new output directory: {destination}")
    development, development_digest = read_workload(Path(development_csv))
    workload, digest = read_workload(Path(workload_csv))
    profile = digest == development_digest
    if len(development) != 1000 or len(workload) != 1000:
        raise ValueError("Phase 04 requires 1,000 requests in each workload")
    if not profile:
        if not freeze:
            raise ValueError("Freeze the development protocol before capturing a held-out run")
        protocol = json.loads(Path(freeze).read_text(encoding="utf-8"))
        if protocol["development_sha256"] != development_digest:
            raise ValueError("Frozen protocol was calibrated against a different development CSV")
    function = run_phase_04.with_options(secrets=[modal.Secret.from_name(HF_SECRET)])
    bundle = json.loads(decompress(function.remote(development, workload, digest, profile, expected_gpu)))
    destination.mkdir(parents=True)
    for index, run in enumerate(bundle["runs"], start=1):
        folder = destination / f"run-{index}"
        folder.mkdir()
        (folder / "manifest.json").write_text(json.dumps(bundle["manifest"], indent=2), encoding="utf-8")
        (folder / "timing.json").write_text(json.dumps(run["timing"]), encoding="utf-8")
        with (folder / "decisions.jsonl").open("w", encoding="utf-8") as output:
            for record in run["decisions"]:
                output.write(json.dumps(record) + "\n")
    print(f"Wrote three Phase 04 runs to {destination}")
