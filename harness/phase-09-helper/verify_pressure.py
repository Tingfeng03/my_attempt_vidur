"""Verify pressure coverage and compare pinned decisions with independent CPU decisions."""

from collections import Counter, defaultdict
import json

from capture_v1 import (
    BASE_IMAGE, EXPECTED_GPU, MODEL, MODEL_REVISION, VLLM_COMMIT, VLLM_VERSION, workload_digest,
)
from pressure_fixtures import FIXTURES, arrivals_at, fixture
from replay_v1 import canonical_state, cpu_state
from simulator.event_queue import EventQueue
from simulator.kv_cache import V1KVCacheAllocator
from simulator.models import V1Request, V1RequestPhase
from simulator.replica_scheduler import V1Scheduler
from simulator.simulator import Simulator


def make_scheduler(options):
    cache = V1KVCacheAllocator(options["capacity"], 16)
    return V1Scheduler(options["slots"], options["budget"], cache)


def make_requests(workload, arrival_times=None):
    return {
        str(row["request_id"]): V1Request(
            row["request_id"],
            row["arrival_seconds"] if arrival_times is None else arrival_times[str(row["request_id"])],
            row["prompt_tokens"], row["output_tokens"],
            prompt_token_ids=tuple(row["prompt_token_ids"]),
        )
        for row in workload
    }


def observe_transitions(scheduler, names):
    cache = scheduler.kv_cache
    pool = cache._block_pool
    original_release = cache.release
    original_evict = pool._evict_cached_block
    observed = dict(releases=[], evictions=[])

    def release(request):
        blocks = list(cache.get_block_ids(request.request_id))
        before = [cache.get_ref_count(block) for block in blocks]
        original_release(request)
        observed["releases"].append(dict(
            victim=names[request.request_id], blocks=blocks, before=before,
            after=[cache.get_ref_count(block) for block in blocks],
            free_order=list(cache.get_free_block_ids()),
            survivor_tables={
                names[r.request_id]: [list(cache.get_block_ids(r.request_id))]
                for r in scheduler.running
            },
        ))

    def evict(block):
        if block.block_hash is not None:
            observed["evictions"].append(block.block_id)
        original_evict(block)

    cache.release = release
    pool._evict_cached_block = evict
    return observed


def selected_items(batch, names):
    if batch is None:
        return []
    return [[names[r.request_id], count]
            for r, count in zip(batch.requests, batch.num_tokens, strict=True)]


def coverage(name, records, requests, compare):
    """Require actual transitions in the reference trace before CPU replay."""
    victims = {}
    cycles = defaultdict(list)
    witnesses = []
    for record in records:
        step = record["step"]
        before = record["before_schedule"]
        after = record["after_schedule"]
        for release in record["releases"]:
            victim = release["victim"]
            victims[victim] = (step, before["requests"][victim]["computed_tokens"], release, set())
            if name == "shared-release" and release["before"] == [2, 2, 1, 1]:
                compare([1, 1, 0, 0], release["after"], f"{name} call {step} release.ref_counts")
                compare(list(reversed(release["blocks"][2:])), release["free_order"][-2:],
                        f"{name} call {step} release.free_order")
                witnesses.append((step, victim))
        for _, _, _, evictions in victims.values():
            evictions.update(record["evictions"])
        for request, scheduled in record["selected"]:
            if request not in victims or request not in before["waiting"]:
                continue
            preempted_at, lost, release, evictions = victims.pop(request)
            reused = after["requests"][request]["computed_tokens"] - scheduled
            reacquired = after["requests"][request]["block_ids"][0][:reused // 16]
            cycles[request].append((preempted_at, step))
            gate = {
                "generated-hits": reused > requests[request].prompt_tokens,
                "surviving-hits": bool(set(reacquired) & set(release["blocks"]) &
                                       set(before["free_order"])) and reused == lost // 16 * 16,
                "evicted-hits": bool(evictions & set(release["blocks"][:lost // 16]))
                                and reused < lost // 16 * 16,
                "repeated": len(cycles[request]) >= 2,
                "shared-release": False,
            }[name]
            if gate:
                repeated_work = max(0, min(scheduled, lost - reused))
                witnesses.append(dict(
                    request=request, cycles=list(cycles[request]), reused=reused,
                    recomputed=repeated_work, first_time_work=scheduled - repeated_work,
                    evictions=sorted(evictions),
                ))
    compare(True, bool(witnesses), f"{name} reference coverage witness")
    return witnesses


def replay(name, manifest, records, workload, options, compare):
    for step, record in enumerate(records, 1):
        compare(step, record["step"], f"{name} call {step} step")
        compare(arrivals_at(name, step), record["arrivals"], f"{name} call {step} arrivals")
    witnesses = coverage(name, records, make_requests(workload), compare)
    calls = replay_calls(name, manifest, records, workload, options, compare)
    print(f"{name} matched {calls} calls. Coverage witnesses {witnesses}")


def check_progress(record, complete, boundary, compare):
    compare(False, complete, f"{boundary} before_schedule.workload_already_complete")
    compare(True, any(record.get(field) for field in ("selected", "releases", "emitted", "completed")),
            f"{boundary} after_step.made_progress")


def replay_calls(name, manifest, records, workload, options, compare):
    scheduler = make_scheduler(options)
    cache = scheduler.kv_cache
    requests = make_requests(workload)
    names = {request.request_id: name for name, request in requests.items()}
    reference_ids = {block: i for i, block in enumerate(manifest["initial"]["free_order"])}
    cpu_ids = {i: i for i in range(cache.total_blocks)}
    observed = observe_transitions(scheduler, names)
    output_history = {request: [] for request in requests}

    def normalize(block, field):
        if block not in reference_ids:
            raise ValueError(f"{field} mismatch\nExpected a physical ID from the initial pool\nActual   {block!r}")
        return reference_ids[block]

    def check_state(expected, boundary):
        actual = canonical_state(cpu_state(scheduler, names), cpu_ids)
        try:
            reference_state = canonical_state(expected, reference_ids)
        except KeyError as error:
            block = error.args[0]
            if block in expected["free_order"]:
                normalize(block, f"{boundary}.free_order")
            for request, state in expected["requests"].items():
                if any(block in group for group in state["block_ids"]):
                    normalize(block, f"{boundary}.requests.{request}.block_ids")
            raise
        compare(reference_state, actual, boundary)
        compare(actual["references"], {i: cache.get_ref_count(i) for i in cpu_ids if cache.get_ref_count(i)},
                f"{boundary}.physical_references")
        for name, request in requests.items():
            compare(output_history[name], request.output_token_ids, f"{boundary}.output_history.{name}")

    check_state(manifest["initial"], f"{name} initial")
    finished = Counter()
    calls = 0
    for calls, record in enumerate(records, 1):
        boundary = f"{name} call {record['step']}"
        check_progress(record, len(finished) == len(requests), boundary, compare)
        for request in record["arrivals"]:
            scheduler.add_request(requests[request])
        check_state(record["before_schedule"], f"{boundary} before_schedule")
        for entries in observed.values():
            entries.clear()
        batch = scheduler.schedule()
        compare(record["selected"], selected_items(batch, names), f"{boundary} after_schedule.selected")
        check_state(record["after_schedule"], f"{boundary} after_schedule")
        if batch is not None:
            expected_prior = tuple(
                record["after_schedule"]["requests"][request]["computed_tokens"] - scheduled
                for request, scheduled in record["selected"]
            )
            compare(expected_prior, batch.computed_before, f"{boundary} after_schedule.computed_before")
        compare([normalize(i, f"{boundary} after_schedule.evictions") for i in record["evictions"]],
                observed["evictions"],
                f"{boundary} after_schedule.evictions")
        release_boundary = f"{boundary} after_schedule.releases"
        expected_releases = [
            {**release, "blocks": [normalize(i, f"{release_boundary}.blocks") for i in release["blocks"]],
             "free_order": [normalize(i, f"{release_boundary}.free_order") for i in release["free_order"]],
             "survivor_tables": {
                 request: [[normalize(i, f"{release_boundary}.survivor_tables.{request}")
                            for i in group] for group in groups]
                 for request, groups in release["survivor_tables"].items()
             }}
            for release in record["releases"]
        ]
        compare(expected_releases, observed["releases"], release_boundary)
        emitted, completed = {}, {}
        expected_emissions = {} if batch is None else {
            names[request.request_id]: 1
            for request in batch.requests
            if request.num_computed_tokens == request.prompt_tokens + request.num_output_tokens
        }
        emissions = record.get("emitted_token_ids")
        if not isinstance(emissions, dict):
            raise ValueError(f"{boundary} after_step.emitted_token_ids mismatch\n"
                             f"Expected a request-to-token mapping\nActual   {emissions!r}")
        compare(expected_emissions, {request: 1 for request in emissions},
                f"{boundary} after_step.emitted_token_ids")
        if batch is not None:
            completed = {
                names[r.request_id]: r.num_output_tokens
                for r in scheduler.on_batch_end(batch, {requests[n].request_id: t for n, t in emissions.items()})
            }
            for request, prior in zip(batch.requests, batch.output_before, strict=True):
                if request.num_output_tokens > prior:
                    emitted[names[request.request_id]] = request.num_output_tokens - prior
        compare(record["emitted"], emitted, f"{boundary} after_step.emitted")
        compare(record["completed"], completed, f"{boundary} after_step.completed")
        finished.update(completed.keys())
        for request, token in record["emitted_token_ids"].items():
            output_history[request].append(token)
        check_state(record["after_step"], f"{boundary} after_step")
    compare({request: 1 for request in requests}, dict(finished), f"{name} final completions")
    compare({n: r.output_tokens for n, r in requests.items()},
            {n: len(r.output_token_ids) for n, r in requests.items()}, f"{name} final outputs")
    check_drained(scheduler, requests, compare, name)
    return calls


def check_drained(scheduler, requests, compare, label):
    cache = scheduler.kv_cache
    compare(False, scheduler.has_unfinished_requests(), f"{label} final queues")
    compare(cache.total_blocks, cache.num_free_blocks, f"{label} final free capacity")
    compare(set(range(cache.total_blocks)), set(cache.get_free_block_ids()), f"{label} final free IDs")
    compare([0] * cache.total_blocks, [cache.get_ref_count(i) for i in range(cache.total_blocks)],
            f"{label} final references")
    for name, request in requests.items():
        compare((), cache.get_block_ids(request.request_id), f"{label} final table {name}")


def rejected_readmission(compare):
    cache = V1KVCacheAllocator(5, 16)
    scheduler = V1Scheduler(4, 16, cache)
    victim = V1Request(0, 0, 48, 2, prompt_token_ids=tuple(range(48)),
                       num_output_tokens=1, output_token_ids=[48], status=V1RequestPhase.RUNNING)
    reader, extra, other = [
        V1Request(i, 0, 16, 2, status=V1RequestPhase.RUNNING) for i in range(1, 4)
    ]
    cache.reserve(victim, 48)
    cache.cache_full_blocks(victim, 0, 48)
    shared, cached1, cached2 = cache.get_block_ids(0)
    cache.reserve(reader, 0, (shared,))
    reader.num_computed_tokens = 16
    for request in (extra, other):
        cache.reserve(request, 16)
        request.num_computed_tokens = 16
    scheduler.running.extend((reader, extra, other))
    victim.num_computed_tokens = 48
    scheduler._preempt(victim)
    pool = cache._block_pool
    lookups = []
    original_lookup = cache.get_computed_blocks

    def state():
        return dict(
            free_count=cache.num_free_blocks,
            free_order=cache.get_free_block_ids(),
            references=tuple(cache.get_ref_count(i) for i in range(5)),
            cached_copies=tuple((key, tuple(copies)) for key, copies in pool._cached_blocks.items()),
            requests=tuple((cache.get_block_ids(r.request_id), r.num_computed_tokens, r.num_output_tokens,
                            tuple(r.output_token_ids), r.status) for r in (victim, reader, extra, other)),
            running=tuple(r.request_id for r in scheduler.running),
            waiting=tuple(r.request_id for r in scheduler.waiting),
        )

    def lookup(request):
        before = state()
        hits, count = original_lookup(request)
        lookups.append((hits, count, before))
        return hits, count

    cache.get_computed_blocks = lookup
    compare(None, scheduler.schedule(), "rejected readmission batch")
    before = lookups[0][2]
    compare(([shared, cached1, cached2], 48), lookups[0][:2], "rejected readmission hits")
    compare(V1RequestPhase.PREEMPTED, victim.status, "rejected readmission status")
    compare(True, len(scheduler.running) < scheduler.max_num_seqs,
            "rejected readmission sequence slot")
    compare(True, 0 < victim.num_new_tokens - 48 <= scheduler.max_num_batched_tokens,
            "rejected readmission token budget")
    compare(2, before["free_count"], "rejected readmission free slots")
    compare(before, state(), "rejected readmission state")
    scheduler.running.remove(extra)
    fresh, = cache.get_block_ids(extra.request_id)
    cache.release(extra)
    batch = scheduler.schedule()
    compare(([shared, cached1, cached2], 48), lookups[1][:2], "retried readmission hits")
    compare([["0", 1]], selected_items(batch, ["0", "1", "2", "3"]), "retried readmission selection")
    compare((48,), batch.computed_before, "retried readmission reused tokens")
    compare((shared, cached1, cached2, fresh), cache.get_block_ids(0), "retried readmission table")
    compare([2, 1, 1, 1], [cache.get_ref_count(i) for i in cache.get_block_ids(0)],
            "retried readmission references")
    compare(49, victim.num_computed_tokens, "retried readmission progress")
    compare(V1RequestPhase.RUNNING, victim.status, "retried readmission status")
    compare((1, [48]), (victim.num_output_tokens, victim.output_token_ids),
            "retried readmission output history")
    compare(0, cache.num_free_blocks, "retried readmission free slots")
    print("Rejected readmission preserved scheduler and cache state. Retry admitted all three hits.")


def integrated(records, workload, options, compare):
    scheduler = make_scheduler(options)
    clock = 0
    arrivals, histories, first, last = {}, {}, {}, {}
    expected_batches = []
    for record in records:
        for name in record["arrivals"]:
            arrivals[name] = clock
        if record["selected"]:
            expected_batches.append((clock, clock + 1, record["selected"]))
            clock += 1
        for name, token in record["emitted_token_ids"].items():
            histories.setdefault(name, []).append(token)
            first.setdefault(name, clock)
            last[name] = clock
    requests = make_requests(workload, arrivals)
    observed = observe_transitions(scheduler, list(requests))
    original_schedule = scheduler.schedule
    attempts = []

    def schedule():
        waiting = {r.request_id: r.status for r in scheduler.waiting}
        release_count = len(observed["releases"])
        batch = original_schedule()
        attempts.append((
            [r["victim"] for r in observed["releases"][release_count:]],
            [str(r.request_id) for r in (() if batch is None else batch.requests)
             if waiting.get(r.request_id) is V1RequestPhase.PREEMPTED],
            batch is None,
        ))
        return batch

    class Generator:
        def generate(self):
            return requests.values()

    class FixedDuration:
        def estimate_seconds(self, batch):
            return 1.0

    scheduler.schedule = schedule
    sim = Simulator(Generator(), EventQueue(), scheduler, scheduler.kv_cache, FixedDuration(),
                    lambda request, index: histories[str(request)][index])
    sim.run()
    compare([(float(start), float(end), work) for start, end, work in expected_batches],
            [(batch.start_time, batch.end_time,
              [[str(i), n] for i, n in zip(batch.request_ids, batch.scheduled_tokens, strict=True)])
             for batch in sim.batch_records], "integrated batches")
    compare([r["victim"] for record in records for r in record["releases"]],
            [v for victims, _, _ in attempts for v in victims], "integrated victims")
    victims = {v for group, _, _ in attempts for v in group}
    resumed = {v for _, group, _ in attempts for v in group}
    compare(True, any(first[v] < last[v] for v in victims & resumed), "integrated resume and emissions")
    compare(Counter({r.request_id: 1 for r in requests.values()}),
            Counter(r.request_id for r in sim.completed_requests), "integrated completions")
    for name, request in requests.items():
        compare(request.output_tokens, len(request.output_token_ids), f"integrated {name} target")
        compare(histories[name], request.output_token_ids, f"integrated {name} output IDs")
        compare(float(first[name]), request.first_token_at, f"integrated {name} first_token_at")
        compare(float(last[name]), request.completed_at, f"integrated {name} completed_at")
    compare(False, bool(sim.events), "integrated final events")
    compare(None, sim.active_batch, "integrated final active batch")
    check_drained(scheduler, requests, compare, "integrated")
    print(f"Integrated pressure passed. Batchless preemption retry observed: "
          f"{any(victims and empty for victims, _, empty in attempts)}")


def verify_pressure(root, focus, compare):
    for name in ([focus] if focus else FIXTURES):
        directory = root / name
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        records = [json.loads(line) for line in (directory / "decisions.jsonl").read_text(
            encoding="utf-8").splitlines()]
        workload, options = fixture(name)
        expected = dict(
            scenario=name, vllm_commit=VLLM_COMMIT, vllm_version=VLLM_VERSION,
            model=MODEL, model_revision=MODEL_REVISION,
            tokenizer_revision=MODEL_REVISION, base_image=BASE_IMAGE, gpu=EXPECTED_GPU,
            cache_state="cold_after_warmup", attention_backends=["FLASH_ATTN_VLLM_V1"],
            fixture=json.loads(json.dumps(options)), seed=options["seed"],
            workload=json.loads(json.dumps(workload)), workload_sha256=workload_digest(workload, None),
            actual_enqueue_groups=[record["arrivals"] for record in records],
            effective=dict(block_size=16, prefix_caching=True, async_scheduling=False,
                           chunked_prefill=True, speculative_decoding=False, policy="fcfs",
                           dtype="torch.float16", max_num_seqs=options["slots"],
                           max_num_batched_tokens=options["budget"], max_model_len=options["max_model_len"],
                           num_gpu_blocks=options["capacity"] + 1, usable_kv_blocks=options["capacity"]),
        )
        compare(expected, {key: manifest[key] for key in expected}, f"{name} manifest")
        replay(name, manifest, records, workload, options, compare)
        if name == "shared-release":
            integrated(records, workload, options, compare)
        elif name == "surviving-hits":
            rejected_readmission(compare)
