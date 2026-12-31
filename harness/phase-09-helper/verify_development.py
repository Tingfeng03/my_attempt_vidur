"""Verify coverage and replay the three development captures."""

from collections import Counter
import json

from capture_v1 import (
    BASE_IMAGE, EXPECTED_GPU, MODEL, MODEL_REVISION, VLLM_COMMIT, VLLM_VERSION, workload_digest,
)
from development_fixtures import BLOCK_SIZE, SCENARIOS, SYSTEM_PREFIX, development_fixture
from verify_pressure import check_progress, replay_calls


def read_records(path):
    with path.open(encoding="utf-8") as source:
        for line in source:
            yield json.loads(line)


def validated_records(name, records, enqueue_groups, workload, compare, *, require_completion=True):
    """Yield a trace with original arrival order and optionally require full completion."""
    targets = {str(row["request_id"]): row["output_tokens"] for row in workload}
    arrivals = []
    completions = {}
    calls = 0
    for calls, record in enumerate(records, 1):
        boundary = f"{name} call {calls}"
        compare(calls, record["step"], f"{boundary} step")
        compare(enqueue_groups[calls - 1] if calls <= len(enqueue_groups) else None,
                record["arrivals"], f"{boundary} arrivals")
        check_progress(record, len(completions) == len(targets), boundary, compare)
        arrivals.extend(record["arrivals"])
        for request, count in record["completed"].items():
            if request in completions:
                raise ValueError(f"{boundary} after_step duplicate completion for {request}")
            completions[request] = count
        yield record

    compare(list(targets), arrivals, f"{name} reference arrival order")
    compare(len(enqueue_groups), calls, f"{name} reference call count")
    if require_completion:
        compare(targets, completions, f"{name} reference completions")


def development_coverage(name, records, enqueue_groups, workload, groups, overlap, compare):
    """Require all requests and witness reuse on fresh admissions."""
    published = {}
    hits = Counter()
    hit_tokens = 0
    resumed_hits = resumed_tokens = preemptions = evictions = 0
    witness = None
    for record in validated_records(name, records, enqueue_groups, workload, compare):
        calls = record["step"]
        boundary = f"{name} call {calls}"
        preemptions += len(record["releases"])
        evictions += len(record["evictions"])
        before = record["before_schedule"]["requests"]
        after = record["after_schedule"]["requests"]
        for request, scheduled in record["selected"]:
            group = groups[int(request)]
            depth = overlap[group]["observed_prefix_tokens"]
            processed = after[request]["computed_tokens"]
            prior = processed - scheduled
            status = before[request]["status"]
            if status == "WAITING":
                compare(True, 0 <= prior <= depth and prior % BLOCK_SIZE == 0,
                        f"{boundary} after_schedule.{request}.cross_request_reuse")
                if prior:
                    source = published.get((group, prior))
                    compare(True, source is not None and source != request,
                            f"{boundary} after_schedule.{request}.prior_publisher")
                    hits[group] += 1
                    hit_tokens += prior
                    threshold = SYSTEM_PREFIX if name == "long-prefix" else 0
                    if prior > threshold and witness is None:
                        witness = (calls, source, request, prior)
            elif status == "PREEMPTED" and prior:
                resumed_hits += 1
                resumed_tokens += prior
            for prefix in range(BLOCK_SIZE, min(processed, depth) + 1, BLOCK_SIZE):
                published.setdefault((group, prefix), request)

    if name != "unrelated":
        compare(True, witness is not None, f"{name} reference cross-request reuse witness")
    resumption_label = "self-reuse hits on resumption" if name == "unrelated" else "resumed hits"
    print(f"{name} recorded {sum(hits.values())} fresh cross-request hits across {len(hits)} groups "
          f"({hit_tokens} tokens). {resumed_hits} {resumption_label} ({resumed_tokens} tokens), "
          f"{preemptions} preemptions, {evictions} evictions.")
    if witness is not None:
        call, earlier, admitted, reused = witness
        print(f"Call {call} admitted request {admitted} with {reused} reused tokens. "
              f"Earlier matching request {earlier}.")


def check_scale_manifest(name, manifest, workload, options, capacity, compare):
    expected = dict(
        scenario=name, vllm_commit=VLLM_COMMIT, vllm_version=VLLM_VERSION,
        model=MODEL, model_revision=MODEL_REVISION, tokenizer_revision=MODEL_REVISION,
        base_image=BASE_IMAGE, gpu=EXPECTED_GPU, cache_state="cold_after_warmup",
        attention_backends=["FLASH_ATTN_VLLM_V1"], seed=options["seed"],
        fixture=json.loads(json.dumps(options)),
        workload_sha256=workload_digest(workload, None),
        effective=dict(block_size=BLOCK_SIZE, prefix_caching=True, async_scheduling=False,
                       chunked_prefill=True, speculative_decoding=False, policy="fcfs",
                       dtype="torch.float16", max_num_seqs=options["slots"],
                       max_num_batched_tokens=options["budget"], max_model_len=options["max_model_len"],
                       num_gpu_blocks=capacity + 1, usable_kv_blocks=capacity),
    )
    compare(expected, {key: manifest[key] for key in expected}, f"{name} manifest")
    compare(len(workload), len(manifest["workload"]), f"{name} manifest.workload length")
    for wanted, captured in zip(workload, manifest["workload"], strict=True):
        compare(dict(wanted, prompt_token_ids=list(wanted["prompt_token_ids"])),
                captured, f"{name} manifest.workload.{wanted['request_id']}")
    override = None if options["capacity"] is None else capacity + 1
    compare(override, manifest["engine_options"].get("num_gpu_blocks_override"), f"{name} capacity override")
    compare(True, capacity > 0, f"{name} positive usable capacity")
    compare(capacity, len(set(manifest["initial"]["free_order"])), f"{name} initial physical blocks")


def verify_development(root, focus, compare):
    for name in ([focus] if focus else SCENARIOS):
        directory = root / name
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        trace = directory / "decisions.jsonl"
        workload, options, groups = development_fixture(name)
        capacity = manifest["effective"]["num_gpu_blocks"] - 1
        check_scale_manifest(name, manifest, workload, options, capacity, compare)
        development_coverage(name, read_records(trace), manifest["actual_enqueue_groups"], workload,
                             groups, options["overlap"], compare)
        calls = replay_calls(name, manifest, read_records(trace), workload,
                             dict(options, capacity=capacity), compare)
        print(f"{name} matched {calls} calls, completed {len(workload)} requests and recovered {capacity} blocks.")
