"""Compare Phase 08 reference traces with independent CPU scheduling."""

from collections import Counter
import json
from pathlib import Path

from capture_v1 import (
    BASE_IMAGE, EXPECTED_GPU, MODEL, MODEL_REVISION, SEED, VLLM_COMMIT, VLLM_VERSION,
    build_workload, workload_digest,
)
from simulator.kv_cache import V1KVCacheAllocator
from simulator.models import V1Request
from simulator.replica_scheduler import V1Scheduler


def canonical_state(state, block_numbers):
    requests = {}
    owners = Counter()
    for name, fields in state["requests"].items():
        groups = fields["block_ids"]
        blocks = [block_numbers[block] for group in groups for block in group]
        owners.update(blocks)
        requests[name] = {**fields, "block_ids": blocks}
    return {
        **state,
        "requests": requests,
        "free_order": [block_numbers[block] for block in state["free_order"]],
        "references": dict(owners),
    }


def cpu_state(scheduler, names):
    cache = scheduler.kv_cache
    return {
        "free_blocks": cache.num_free_blocks,
        "free_order": list(cache.get_free_block_ids()),
        "running": [names[r.request_id] for r in scheduler.running],
        "waiting": [names[r.request_id] for r in scheduler.waiting],
        "requests": {
            names[r.request_id]: dict(status=r.status.name, computed_tokens=r.num_computed_tokens,
                                      output_tokens=r.num_output_tokens,
                                      block_ids=[cache.get_block_ids(r.request_id)])
            for r in (*scheduler.running, *scheduler.waiting)
        },
    }


def replay(manifest, records, compare):
    effective = manifest["effective"]
    cache = V1KVCacheAllocator(effective["usable_kv_blocks"], effective["block_size"])
    scheduler = V1Scheduler(effective["max_num_seqs"], effective["max_num_batched_tokens"],
                            cache, effective["prefix_caching"])
    workload = manifest["workload"]
    names = [str(row["request_id"]) for row in workload]
    requests = {
        name: V1Request(i, row["arrival_seconds"], row["prompt_tokens"], row["output_tokens"],
                        prompt_token_ids=tuple(row["prompt_token_ids"]))
        for i, (name, row) in enumerate(zip(names, workload, strict=True))
    }
    arrivals = []
    finished = {}
    reused_on_admission = {}
    initial = manifest["initial"]
    reference_numbers = {block: i for i, block in enumerate(initial["free_order"])}
    cpu_numbers = {i: i for i in range(cache.total_blocks)}

    def check_state(expected, boundary):
        actual = canonical_state(cpu_state(scheduler, names), cpu_numbers)
        compare(canonical_state(expected, reference_numbers), actual, boundary)
        compare(actual["references"], {
            block: cache.get_ref_count(block) for block in cpu_numbers if cache.get_ref_count(block)
        }, f"{boundary}.pool_references")

    check_state(initial, "Call 0 initial")
    for step, record in enumerate(records, start=1):
        boundary = f"Call {step}"
        compare(step, record["step"], f"{boundary}.step")
        for name in record["arrivals"]:
            if name in arrivals or name not in requests:
                raise ValueError(f"{boundary}.arrivals unexpected request {name!r}")
            scheduler.add_request(requests[name])
            arrivals.append(name)
        check_state(record["before_schedule"], f"{boundary} before_schedule")
        batch = scheduler.schedule()
        selected = [] if batch is None else [
            [names[r.request_id], tokens] for r, tokens in zip(batch.requests, batch.num_tokens, strict=True)
        ]
        compare(record["selected"], selected, f"{boundary} after_schedule.selected")
        check_state(record["after_schedule"], f"{boundary} after_schedule")

        emitted = {}
        completed = {}
        if batch is not None:
            for request, prior in zip(batch.requests, batch.computed_before, strict=True):
                name = names[request.request_id]
                reused_on_admission.setdefault(name, prior)
            expected_output_ids = record["emitted_token_ids"]
            compare(record["emitted"], {name: 1 for name in expected_output_ids},
                    f"{boundary} after_step.emitted_token_ids")
            predicted_emissions = {
                names[request.request_id]: 1
                for request, before in zip(batch.requests, batch.output_before, strict=True)
                if request.num_computed_tokens == request.prompt_tokens + before
            }
            compare(record["emitted"], predicted_emissions, f"{boundary} after_step.emitted")
            supplied = {requests[name].request_id: token for name, token in expected_output_ids.items()}
            completed_requests = scheduler.on_batch_end(batch, supplied)
            for request, previous in zip(batch.requests, batch.output_before, strict=True):
                count = request.num_output_tokens - previous
                if count:
                    emitted[names[request.request_id]] = count
                    compare(expected_output_ids[names[request.request_id]], request.output_token_ids[-1],
                            f"{boundary} after_step.output_token_ids.{names[request.request_id]}")
            for request in completed_requests:
                name = names[request.request_id]
                if name in finished:
                    raise ValueError(f"{boundary} after_step: request {name!r} completed twice")
                finished[name] = completed[name] = request.num_output_tokens
        compare(record["emitted"], emitted, f"{boundary} after_step.emitted")
        compare(record["completed"], completed, f"{boundary} after_step.completed")
        check_state(record["after_step"], f"{boundary} after_step")

    compare(names, arrivals, "Final arrival order")
    compare({name: request.output_tokens for name, request in requests.items()}, finished, "Final completions")
    compare(False, scheduler.has_unfinished_requests(), "Final unfinished requests")
    compare(cache.total_blocks, cache.num_free_blocks, "Final free capacity")
    compare({}, cpu_state(scheduler, names)["requests"], "Final active requests")
    for request in requests.values():
        compare((), cache.get_block_ids(request.request_id), f"Final ownership.{request.request_id}")
    return reused_on_admission


def verify_scenario(scenario, enabled, records, reuse, compare):
    for record in records:
        before = record["before_schedule"]["running"]
        after = record["after_schedule"]["waiting"]
        compare([], [name for name in before if name in after],
                f"{scenario} call {record['step']} preempted requests")
    if not enabled:
        compare({}, {name: count for name, count in reuse.items() if count}, f"{scenario} APC off reuse")
        return
    expected = (
        {"1": 32, "3": 48, "5": 48, "7": 64, "9": 0, "11": 16, "13": 32}
        if scenario == "prefix" else {"1": 32, "2": 32, "3": 0, "4": 0}
    )
    compare(expected, {name: reuse[name] for name in expected}, f"{scenario} APC on reuse")
    first = records[0]
    compare(["0", "1"], first["arrivals"], f"{scenario} call 1 concurrent arrivals")
    compare([["0", 33], ["1", 1]], first["selected"], f"{scenario} call 1 selection")
    after = first["after_schedule"]["requests"]
    shared = after["0"]["block_ids"][0][:2]
    compare(shared, after["1"]["block_ids"][0][:2], f"{scenario} call 1 sharing")
    if scenario == "sharing":
        compare({"0": 1}, first["completed"], "sharing call 1 one reader releases")
        compare(shared, first["after_step"]["requests"]["1"]["block_ids"][0][:2],
                "sharing call 1 remaining reader retains prefix")
        evictor = next(record for record in records if "3" in record["arrivals"])
        compare(0, evictor["after_schedule"]["free_blocks"], "sharing constrained allocation.free_blocks")


def verify_pair(root: Path, scenario, compare):
    workload, groups = build_workload(scenario)
    digest = workload_digest(workload, groups)
    for name, enabled in (("apc-on", True), ("apc-off", False)):
        directory = root / name
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        records = [json.loads(line) for line in
                   (directory / "decisions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        for field, expected in dict(scenario=scenario, vllm_commit=VLLM_COMMIT,
                                    vllm_version=VLLM_VERSION, base_image=BASE_IMAGE,
                                    model=MODEL, model_revision=MODEL_REVISION,
                                    tokenizer_revision=MODEL_REVISION, gpu=EXPECTED_GPU, seed=SEED,
                                    attention_backends=["FLASH_ATTN_VLLM_V1"],
                                    cache_state="cold_after_warmup", workload_sha256=digest).items():
            compare(expected, manifest[field], f"{scenario} {name} manifest.{field}")
        compare(digest, workload_digest(manifest["workload"], manifest["enqueue_groups"]),
                f"{scenario} {name} serialized workload digest")
        effective = manifest["effective"]
        for field, expected in dict(prefix_caching=enabled, chunked_prefill=True,
                                    async_scheduling=False, speculative_decoding=False,
                                    policy="fcfs", dtype="torch.float16", block_size=16,
                                    max_num_seqs=2, max_model_len=112,
                                    max_num_batched_tokens=96 if scenario == "sharing" else 64,
                                    num_gpu_blocks=7 if scenario == "sharing" else 17,
                                    usable_kv_blocks=6 if scenario == "sharing" else 16).items():
            compare(expected, effective[field], f"{scenario} {name} effective.{field}")
        offset = 0
        expected_arrivals = []
        for size in groups:
            expected_arrivals.append([str(row["request_id"]) for row in workload[offset:offset + size]])
            offset += size
        compare(expected_arrivals, [r["arrivals"] for r in records if r["arrivals"]],
                f"{scenario} {name} enqueue groups")
        reuse = replay(manifest, records, compare)
        verify_scenario(scenario, enabled, records, reuse, compare)
        print(f"{scenario} {name} matched {len(records)} reference calls.")
