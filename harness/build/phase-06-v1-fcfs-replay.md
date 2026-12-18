# Phase 06 — Replay V1 FCFS scheduling on CPU

Approved on 2026-12-17.

## Objective and scope

Reproduce the [Phase 05 capture](phase-05-v1-fcfs-reference.md) with the simulator and independently verify FCFS admission under sequence contention. Use one replica, one active batch, ample KV capacity and a fixed positive batch duration. This isolates scheduling decisions from timing error. [Roadmap](../../PLANS.md#v1-fcfs-baseline)

Keep the legacy schedulers and frozen predictor available for regression. Defer KV pressure, eviction, recomputation and large-scale replay to Phase 07. Timing validation and alternative policies remain later work. No new GPU run or policy framework is required.

## Design

- The V1 scheduler owns ordered waiting and running queues. Arrivals join waiting. Schedule running requests in order before admitting waiters from the head. Respect both the shared token budget and the sequence limit. Admission consumes a slot until completion, including across partial prefills. Batch membership never determines queue membership.
- The simulator owns event ordering, the active batch, timestamps and completion records. Process all events at a timestamp before dispatch. Notify the scheduler of arrivals and batch results. Check both queues and the active batch for unfinished work at termination. Expose read-only snapshots for verification.
- Use a separate V1 request representation. Keep prompt length and target output length distinct from generated outputs and computed tokens. Preserve the legacy request fields used by the [predictor](../../simulator/predictor.py) and [metrics](../../simulator/metrics.py). Keep pre-step context available for future timing work.
- At scheduling, compute outstanding work as `prompt_tokens + num_output_tokens - num_computed_tokens`. Here `num_output_tokens` counts outputs already emitted. Schedule up to the remaining budget, reserve KV for scheduled tokens through the [allocator](../../simulator/kv_cache.py) and advance computed tokens once. Preserve the pre-step counts in the batch observation.
- At batch end, emit one token for each scheduled request that caught up to its pre-step prompt plus output history. A partial prompt emits nothing. Record first emission once. On reaching the target, remove the request from running, release KV and record completion exactly once. An emitted token consumes KV only when subsequently computed.

## Implementation and acceptance

For each increment, predict the outcome, run a focused check that exposes the missing behavior, implement the smallest change and repeat the check. Run the full unit suite after each passing increment. A missing helper or import is insufficient evidence of a scheduling mismatch.

### 1. Smoke replay

1. Build the CPU comparator around the simulator. Read `.venv/phase-05-modal/fcfs-smoke/manifest.json` and `decisions.jsonl` from the same directory. Validate the pinned configuration and use the manifest workload and effective limits. Feed only the recorded arrival groups into each call. Keep expected selections, progress and KV snapshots exclusively for comparison. If the files are missing, report the paths and refer to the [Phase 05 recovery instructions](phase-05-v1-fcfs-reference.md).
2. Check unified accounting on a fresh prompt, a partially computed prompt and a request with one outstanding decode token. Verify progress persists across calls.
3. Add running-first scheduling and FCFS admission with 64 shared tokens, two slots and 16-token blocks. Start with 7,521 usable blocks, excluding the reserved physical block. [Capacity rationale](../context/phase-05-v1-fcfs-reference-context.md)
4. Verify emissions, completions and KV release through the simulator's batch-end path. Compare ordered queues, request status, computed and output counts, per-request blocks and free blocks before scheduling, after scheduling and after execution. Also compare ordered selections, emissions and completion counts for every call.

| Call | Ordered scheduled tokens | New emissions | Free blocks after scheduling | Free blocks after execution |
|---|---|---|---:|---:|
| 1 | A 16 | A | 7,520 | 7,520 |
| 2 | A 1, B 63 | A | 7,515 | 7,515 |
| 3 | A 1, B 33 | A, B | 7,513 | 7,513 |
| 4 | A 1, B 1 | A, B | 7,512 | 7,521 |

Require exactly four calls. B retains 63 computed tokens after call 2 and first emits on call 3. A finishes with four outputs and B with two. Both queues, the active batch and KV allocations must be empty at exit.

### 2. Independent queue check

Use a synthetic fixture with one sequence slot, 64 tokens per call, 16 blocks of 16 tokens and one simulated second per batch. Run the event loop without loading the smoke files.

| Request | Arrival in seconds | Prompt tokens | Target outputs |
|---|---:|---:|---:|
| A | 0 | 80 | 2 |
| B | 0.25 | 8 | 1 |
| C | 0.50 | 8 | 1 |

Expect five successive batches of A 64, A 16, A 1, B 8 and C 8. B and C arrive during A's first chunk. Both must remain waiting in that order through A's final dispatch, even with spare token budget on calls 2 and 3. A completes before B is admitted, then B completes before C is admitted. Verify exact output counts, single completions, empty queues, no active batch and all 16 blocks free.

## Verification from the repository root

Both checks must run independently, exit nonzero on mismatch and identify the first differing call, boundary and field with expected and actual values. Verify diagnostics with a deliberately mismatched expectation in memory. Preserve the saved capture.

~~~powershell
.\.venv\Scripts\python.exe -B harness/phase-06-helper/verify_v1.py --check smoke
.\.venv\Scripts\python.exe -B harness/phase-06-helper/verify_v1.py --check queue
.\.venv\Scripts\python.exe -B -m unittest discover -s tests
git diff --check
~~~

Review both checks and the legacy regression results before closeout. Record observed evidence separately under the [repository instructions](../../AGENTS.md). Phase 07 requires separate approval.
