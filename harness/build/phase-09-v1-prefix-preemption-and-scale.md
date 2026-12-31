# Phase 09 — V1 prefix caching under preemption and at scale

**Approved 2026-12-30.** [Roadmap](../../PLANS.md#v1-fcfs-baseline) · [Phase 08 context](../context/phase-08-v1-automatic-prefix-caching-context.md) · [Phase 09 context](../context/phase-09-v1-prefix-preemption-and-scale-context.md) · [Build log](../build-log.md)

## Goal and scope

Verify that the CPU simulator reproduces pinned vLLM V1 FCFS decisions when automatic prefix caching (APC), shared ownership and preemption interact. Use small fixtures to isolate difficult transitions and four independent 1,000-request runs to check sustained behavior. All three checks below are mandatory. The user added `prefix-stress` during Phase 09 planning to cover interactions beyond the two roadmap checks.

| Check | Workload and capacity | Required evidence |
|---|---|---|
| `prefix-pressure` | Small deterministic fixtures, constrained capacity per fixture | All five replay increments, rejected readmission and integrated event-loop checks pass |
| `prefix-development` | Three separate 1,000-request runs at normal engine capacity | Exact parity for unrelated, shared-system and long-prefix prompts |
| `prefix-stress` | One heterogeneous 1,000-request run at reduced capacity | Exact parity with observed preemption and eviction in the same run |

Keep one replica, one active batch, full attention, 16-token blocks, chunked prefill and APC enabled. Disable speculation and asynchronous scheduling. Use recorded scheduler-call arrivals and a fixed positive step duration. Preserve the legacy simulator, frozen predictor and earlier controls. Exclude predictor changes, performance claims, real conversational datasets and policy comparisons. Timing belongs to Phase 10 and independent held-out validation to Phase 11.

## Start after approval

Follow [AGENTS.md](../../AGENTS.md). The user writes application code. Read the roadmap, this build, prior context and build log. Create `harness/context/phase-09-v1-prefix-preemption-and-scale-context.md` only when the approved phase begins. Start with 09.1a only. Explain the relevant pinned behavior, ask for one prediction at a time and offer hints before solutions.

For each implementation increment, predict an observable result, run the focused check, address any demonstrated gap, repeat the check and run the unit suite. A missing CLI option alone does not establish a behavioral failure. If existing behavior passes, retain the evidence and avoid unnecessary changes. Resolve discrepancies with the pinned reference before advancing.

## 09.1 — Isolate preemption and resumption

Trace the [pinned scheduler](https://github.com/vllm-project/vllm/blob/42172ad18fbc22c89d0063184e4570cc84186e16/vllm/v1/core/sched/scheduler.py) and [KV manager](https://github.com/vllm-project/vllm/blob/42172ad18fbc22c89d0063184e4570cc84186e16/vllm/v1/core/kv_cache_manager.py) through victim selection, release, requeue, lookup and readmission. Compare [V1Scheduler](../../simulator/replica_scheduler.py) and [V1KVCacheAllocator](../../simulator/kv_cache.py).

Work through 09.1a–e in order. Capture each transition on Modal and replay it on CPU. Use small deterministic arrival groups and capacities, with no minimum request count. Select a single fixture during development. The unfiltered `prefix-pressure` check must run the full suite, including the two additional CPU checks below. A filtered pass cannot establish suite coverage.

### 09.1a — Preempt a reader with shared and private blocks

Predict how many physical blocks become free when a victim releases two shared and two private blocks while another reader remains. Compare the victim, surviving reader's table, references removed, physical IDs returned to the free queue and release order.

Count preemption when a running request relinquishes its table and requeues. Count eviction when a cached physical copy loses its mapping through reclamation. A zero-reference block can remain cached. Record transitions within a call when reallocation would hide them in the net free count.

### 09.1b — Resume with surviving cached blocks

Resume before reclamation. Compare the reacquired block IDs, including a previously free cached block, reused tokens and newly scheduled work.

**Required CPU check for rejected readmission.** Exercise the scheduler's waiting path with a previously preempted request. Arrange three eligible hits, one still held by another reader and two free but cached. The next computation needs one fresh block. With only two blocks free, the request needs three free slots and must remain waiting. Check that lookup actually found all three hits and that sequence and token budgets permit admission. This isolates the [capacity check](../../simulator/kv_cache.py#L224).

Snapshot immediately before lookup and after rejection, isolating the attempt from other work in the same call. Require identical free count and order, physical reference counts, cached mappings and copy order, request block tables, computed progress, output history, status and queue position. Release one unrelated block and retry with the same hits. Require successful admission, each reference acquired once, one fresh allocation and reuse credited once. A standalone `can_reserve()` result cannot establish scheduler-level state preservation.

### 09.1c — Resume with generated-token cache hits

Phase 08 registers full blocks using prompt and emitted IDs, while lookup uses only the prompt. Investigate whether a resumed request can reuse blocks containing generated tokens. For example, with 64 prompt tokens, 33 emitted tokens and 96 processed tokens, prompt-only lookup permits 48 tokens. Lookup over the available history with one token reserved could permit 96 if all six blocks survive. Verify the lookup limit and actual hits against the reference before changing either path.

Require an actual hit extending beyond the prompt into previously processed output IDs. Compare reused positions, work and output counts for each admission. The [Phase 08 replay](../phase-08-helper/replay_v1.py) retains only the first admission's reuse per request. Track subsequent admissions separately so a first hit cannot satisfy this gate.

### 09.1d — Resume after partial or complete eviction

Force reclamation before the victim resumes. Compare the evicted copies, contiguous hits, resume order and lost progress recomputed. Distinguish recomputation of previously processed positions from processing a token for the first time.

### 09.1e — Preempt the same request repeatedly

Require at least two distinct preemption and resumption cycles for one request. Match victim and resume calls, preserved output history and first emission, with no duplicate emission or leaked references.

### Integrated pressure check and 09.1 acceptance

**Required CPU integration check.** Also run at least one pressure fixture through [`Simulator.run()`](../../simulator/simulator.py#L42) with APC enabled, fixed positive batch duration and a deterministic output-token provider. Choose a victim that emits before preemption and emits again after resumption. Use fresh state and reproduce the fixture's arrival groups on the simulated clock. Let the event loop dispatch arrivals, schedule work and finish batches. Observe the actual victim and subsequent readmission so an unpressured run cannot pass.

Compare batch membership and scheduled work with the fixture. Derive expected timestamps from fixed-duration batch ends and observed emissions. Require `first_token_at` to equal the original first emission time through resumption and `completed_at` to equal the final emission time. Verify one active batch at most, no overlapping batches, no stall, exactly one completion per ID at target length, drained queues and events, `active_batch is None`, zero request references and restored free capacity. If preemption leaves no batch and runnable work remains, verify redispatch without an unrelated arrival. Report whether this retry path occurred. Fixed-clock timestamps establish event handling only.

Require all five transitions and both CPU checks before large-scale replay. A missing transition calls for a revised fixture or an explicit review of the gate if the pinned engine makes it unreachable.

## 09.2 — Validate three controlled workloads

Use all rows of the [Phase 02 development CSV](../../data/workloads/phase-02-development.csv) for each scenario and for 09.3. Preserve IDs, arrival offsets, tie order, prompt lengths and output targets. Generate each entire workload once before partitioning arrivals. Share the same deterministic prompt IDs between Modal and CPU. Preserve [Phase 08 fixture behavior](../../simulator/prefix_fixtures.py).

| Scenario | Fixture check | Reference coverage |
|---|---|---|
| `unrelated` | No shared first full block across requests | Zero cross-request reuse. Report any self-reuse on resumption separately |
| `shared-system` | Multiple groups with common system prefixes and distinct suffixes | Actual full-block reuse between group members |
| `long-prefix` | Repeated longer prefixes among compatible lengths, with distinct suffixes | Actual multi-block reuse beyond the system-prefix length |

Check generated token overlap independently of the allocator. Record intended and observed overlap by group. Run each cold scenario at normal engine capacity and replay its own observed arrival groups. Do not force identical scheduler-call groupings across different reference runs.

## 09.3 — Stress heterogeneous sharing

Mix unrelated prompts, shared system prompts, hierarchical branches and repeated long prefixes with distinct suffixes. Include variable and non-block-aligned overlap. Explicitly assign hot groups with frequent returns, warm groups with longer gaps and cold groups with rare or unique appearances. Include bursts and interleaved returns by assigning identities to existing rows. Verify group frequencies, reuse distances in request order and shared depths from the generated fixture.

Choose and record seeds, proportions, prefix lengths, group sizes and locality parameters during fixture design. Freeze the tokens and input order before capacity trials. Use preliminary pinned runs to find a reduced capacity that permits all requests to finish while producing both preemption and cached-block eviction. Record trial capacities and selection rationale. Freeze the chosen configuration before comparing simulator results.

Require at least one running-request preemption and one cached-block eviction in this reference run, plus observed concurrent sharing and prefix reuse. Report counts for hits, partial hits, reused tokens, evictions, preemptions, repeated victims and resumptions with reuse or recomputation. Report peak concurrent owners of a block. The specialized resumption cases are mandatory across 09.1 and need not recur here.

## Capture and replay contract

Follow [Phase 05 provenance](phase-05-v1-fcfs-reference.md). Use vLLM commit `42172ad18fbc22c89d0063184e4570cc84186e16`, the same model revision and one verified Modal A100-SXM4-80GB. Warm the engine, reset APC and verify the initial state separately for every fixture. Enforce fixed output lengths. Save a manifest and decision trace per run in fresh directories. Include effective flags, backend, token and sequence limits, usable capacity, initial free order, seed, generator parameters, workload digest and actual enqueue groups. Preserve prior captures.

Adapt the [collector](../phase-08-helper/capture_v1.py) and [replay](../phase-08-helper/replay_v1.py) without inheriting the Phase 08 sharing fixture's group drains or prohibition on preemption. Use initial free-queue position to normalize physical IDs. Identify any references derived from tables. Record enough allocation and eviction detail to distinguish physical copies of identical content.

For every check, require all of the following.

1. Validate workload identity, capture completeness and required reference coverage before accepting parity. Report counts and witness calls for mandatory transitions. Fail a trace that misses required coverage even if replay agrees.
2. Drive CPU scheduling independently from workload, effective limits and enqueue groups. Supply captured output IDs only at emission, preserving them through preemption. This tests emission and accounting with reference content, without validating model generation.
3. Compare before scheduling, after scheduling and after execution on every call. Match queue and selection order, victims and resumptions, per-request reused and newly scheduled tokens, computed progress, emissions, completions, ordered tables, shared ownership, reference counts, evictions and free capacity. Charge only new scheduled work against the step budget.
4. Require exactly one completion per input ID at its target output length, empty scheduler queues, no remaining request references and restoration of initial free capacity. Valid unreferenced cached content may remain. Verify pending events and timestamps in the integrated run, since direct scheduler replay bypasses event dispatch.
5. Extend [verify_v1.py](../phase-06-helper/verify_v1.py) with independent checks. Exit nonzero on failure. Report scenario, first differing call, boundary, field, expected and actual values for mismatches. Test diagnostics with an in-memory mismatch and a missing coverage witness.

## Planned commands and closeout

Run from the repository root. The Phase 09 commands below are proposed interfaces to implement. Each capture root holds one subdirectory per fixture or scenario with `manifest.json` and `decisions.jsonl`. The verifier should discover the matching root by check name. Record final paths and effective capacities for reproduction.

For focused development, add `--fixture` to the pressure collector and verifier. Use `shared-release`, `surviving-hits`, `generated-hits`, `evicted-hits` or `repeated` for 09.1a–e respectively. For example, after capture run `.\.venv\Scripts\python.exe -B harness/phase-06-helper/verify_v1.py --check prefix-pressure --fixture surviving-hits`. Include the rejection check with `surviving-hits` and the integration check with its chosen fixture.

~~~powershell
.\.venv\Scripts\python.exe -X utf8 -B -m modal run harness/phase-09-helper/capture_v1.py --scenario prefix-pressure --output-dir .venv/phase-09-modal/prefix-pressure
.\.venv\Scripts\python.exe -B harness/phase-06-helper/verify_v1.py --check prefix-pressure
.\.venv\Scripts\python.exe -X utf8 -B -m modal run harness/phase-09-helper/capture_v1.py --scenario prefix-development --output-dir .venv/phase-09-modal/prefix-development
.\.venv\Scripts\python.exe -B harness/phase-06-helper/verify_v1.py --check prefix-development
.\.venv\Scripts\python.exe -X utf8 -B -m modal run harness/phase-09-helper/capture_v1.py --scenario prefix-stress --output-dir .venv/phase-09-modal/prefix-stress
.\.venv\Scripts\python.exe -B harness/phase-06-helper/verify_v1.py --check prefix-stress
~~~

Run all earlier controls with their established APC settings and compare the legacy rescore with the accepted [seed-406 report](../../artifacts/phase-04/report-406.json), excluding only wall time.

~~~powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests
.\.venv\Scripts\python.exe -B harness/phase-06-helper/verify_v1.py --check smoke
.\.venv\Scripts\python.exe -B harness/phase-06-helper/verify_v1.py --check queue
.\.venv\Scripts\python.exe -B harness/phase-06-helper/verify_v1.py --check blocks
.\.venv\Scripts\python.exe -B harness/phase-06-helper/verify_v1.py --check pressure
.\.venv\Scripts\python.exe -B harness/phase-06-helper/verify_v1.py --check development
.\.venv\Scripts\python.exe -B harness/phase-06-helper/verify_v1.py --check prefix
.\.venv\Scripts\python.exe -B harness/phase-06-helper/verify_v1.py --check sharing
.\.venv\Scripts\python.exe -B harness/phase-02-helper/verify_phase_02_workload.py
.\.venv\Scripts\python.exe -B harness/phase-03-helper/verify_phase_03.py
.\.venv\Scripts\python.exe -B harness/phase-04-helper/refine_timing.py score --csv data/workloads/phase-04-held-out-406.csv --capture artifacts/phase-04/held-out-406 --candidate artifacts/phase-04/frozen-406.json --report .venv/phase09-closeout-legacy-406.json
git diff --check
~~~

Require all three checks and regressions to pass. Review findings, evidence gaps, limitations and phase context before proposing a build-log entry for approval. Keep the learning review separate from technical acceptance. Phase 10 requires separate approval.
