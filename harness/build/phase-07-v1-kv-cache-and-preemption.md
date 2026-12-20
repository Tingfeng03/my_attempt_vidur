# Phase 07 — V1 physical KV-cache management and preemption

Approved on 2026-12-20 for user-led implementation on `feat/v1-baseline`. [Roadmap](../../PLANS.md#v1-fcfs-baseline) · [Design context](../context/phase-07-v1-kv-cache-and-preemption-context.md)

## Goal and boundaries

Reproduce the pinned vLLM V1 FCFS scheduler's decisions under KV pressure, then validate a 1,000-request replay. Preserve the [Phase 06 controls](phase-06-v1-fcfs-replay.md) and legacy regression paths. Use one replica, one active batch, chunked prefill, a shared token budget and a fixed positive batch duration. Keep automatic prefix caching (APC), speculation and asynchronous scheduling disabled.

Leave prefix lookup, sharing, eviction of cached prefixes, V1 predictor and metrics integration, latency and throughput validation, alternative policies and GPU tensor simulation outside this phase.

## Start here in the implementation chat

Begin with 07A only. Follow [AGENTS.md](../../AGENTS.md). The user writes application code. Explain the next small task, ask for a prediction, guide the user through the focused check and review their implementation. For each increment, observe a meaningful failure, implement the smallest change, rerun the same check and run the unit suite. Missing files, imports or CLI options do not establish a behavioral failure.

### 07A — Physical allocation on CPU

1. Start with a deterministic `blocks` fixture. Use 16-token blocks and the [smoke manifest](../../.venv/phase-05-modal/fcfs-smoke/manifest.json)'s initially free capacity. No GPU run is required. First predict what changes between 16 and 17 computed tokens. Check actual block identities, reference counts and free capacity.
2. Introduce `KVCacheBlock` and a separate `V1KVCacheAllocator` in [kv_cache.py](../../simulator/kv_cache.py). Implement reservation, release and read-only observations. Keep one physical pool design suitable for both future APC settings.
3. Integrate the allocator into [V1Scheduler](../../simulator/replica_scheduler.py), the [simulator](../../simulator/simulator.py) and [replay harness](../phase-06-helper/verify_v1.py). Preserve the legacy allocator and the existing smoke and queue expectations.

Pass when the first 16 tokens occupy one block, token 17 adds one distinct block without replacing the first, and release restores all capacity. Exercise an over-capacity reservation and verify unchanged tables, references and free queue. Each occupied physical block counts once. Check that no free ID is duplicated or owned. Both Phase 06 checks must still pass.

### 07B — Pressure and recomputation

1. Capture a small constrained run with at least one running victim that resumes and completes. Confirm the trace exposes the actual victim, requeue order and resume call before implementing pressure handling.
2. Compare the current scheduler with the trace. Implement running-request retries, whole-request preemption and requeue. Verify waiting admission separately. Exercise multiple victims and a blocked head waiter with focused fixtures if the trace misses them.
3. Verify resumed computation across chunk boundaries. Preserve generated outputs and the original simulated first-token timestamp. Emit only when caught up. Verify that the simulator reports an infeasible workload without looping indefinitely. Resolve the diagnostic approach against the pinned behavior described in the context.

Pass when victim order, queue transitions, resumed selections, recomputed work, block counts, emissions and completions agree call by call. Each request must finish exactly once at its declared output length. Verify release and drain as below.

### 07C — Development replay

After `pressure` passes, capture the [Phase 02 development workload](../../data/workloads/phase-02-development.csv) on the pinned V1 engine. Replay all 1,000 requests with that capture's effective limits and arrival groups. Require exact decision and cache parity at every recorded boundary. All 1,000 requests must complete once at their declared output lengths.

## Capture and comparison contract

Reuse the [Phase 05 environment and provenance checks](phase-05-v1-fcfs-reference.md) on one Modal A100-SXM4-80GB, including commit `42172ad18fbc22c89d0063184e4570cc84186e16`, model revision and fixed output lengths. Record effective settings, workload identity, initially free capacity and actual scheduler-call arrivals. Preserve the original smoke capture.

Proposed new capture interface, to implement in 07B and 07C. Save paired `manifest.json` and `decisions.jsonl` files under each fresh output directory. Confirm the final commands and paths when the collector exists.

~~~powershell
.\.venv\Scripts\python.exe -X utf8 -B -m modal run harness/phase-07-helper/capture_v1.py --scenario pressure --output-dir .venv/phase-07-modal/pressure
.\.venv\Scripts\python.exe -X utf8 -B -m modal run harness/phase-07-helper/capture_v1.py --scenario development --output-dir .venv/phase-07-modal/development
~~~

Drive CPU decisions from workload, limits and recorded enqueue groups alone. Compare ordered queues, status, computed and emitted counts, per-request blocks and free capacity before scheduling, after scheduling and after execution. Compare selections, scheduled tokens, preemptions, resumptions, recomputed tokens, emissions and completions. Use expected decisions only for comparison. Check that both queues, active batch, pending events and block ownership drain, with starting free capacity restored.

## Planned verification from the repository root

Extend the existing CLI with independently runnable checks. Fail nonzero on mismatch and identify the first differing call, boundary and field with expected and actual values. Test diagnostics with an in-memory mismatch. Keep saved traces intact.

~~~powershell
.\.venv\Scripts\python.exe -B harness/phase-06-helper/verify_v1.py --check blocks
.\.venv\Scripts\python.exe -B harness/phase-06-helper/verify_v1.py --check smoke
.\.venv\Scripts\python.exe -B harness/phase-06-helper/verify_v1.py --check queue
.\.venv\Scripts\python.exe -B harness/phase-06-helper/verify_v1.py --check pressure
.\.venv\Scripts\python.exe -B harness/phase-06-helper/verify_v1.py --check development
.\.venv\Scripts\python.exe -B -m unittest discover -s tests
git diff --check
~~~

Before closeout repeat the Phase 02–04 legacy regression commands from the [Phase 06 technical closeout](../build-log.md) using a fresh local seed-406 report path. Compare with the accepted results. Review findings and limitations, update context and follow repository approval rules for the build log. Conduct the separate learning review. Phase 08 requires explicit approval.
