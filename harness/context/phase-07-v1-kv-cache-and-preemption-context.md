# Phase 07 context — V1 KV-cache management and preemption

The user approved the [Phase 07 build](../build/phase-07-v1-kv-cache-and-preemption.md) and this handoff on 2026-12-20. The design decisions below come from that discussion. The [Phase 06 closeout](../build-log.md) is the prior verification baseline. Keep the user as primary implementer.

## Ownership and the first integration risk

- Keep the legacy allocator intact. The [legacy scheduler](../../simulator/replica_scheduler.py) reads `cached_tokens` directly. The actual V1 class is `V1Scheduler`. It currently skips a running request whose reservation fails. The scheduler owns victim selection and queue changes, the allocator owns physical memory, and the [event loop](../../simulator/simulator.py) owns timestamps, active batch and completion records. Pass the same allocator instance to scheduler and simulator.
- The [Phase 06 harness](../phase-06-helper/verify_v1.py) constructs the legacy allocator in both fixtures, derives free blocks from rounded token counts and checks `cached_tokens` at exit. Replace those V1 observations with actual block tables, references and free-pool state. Otherwise the comparator could miss leaked or duplicated blocks. Preserve queue-check independence from the smoke files. See [capture recovery](../build/phase-05-v1-fcfs-reference.md) if the workspace-local manifest is missing.
- The [Phase 05 manifest rationale](phase-05-v1-fcfs-reference-context.md) explains why smoke uses 7,521 initially free blocks out of 7,522 configured. Read each new capture's usable capacity independently. The original collector reports block counts, so use local invariants to verify identities where the trace lacks IDs.

## Allocation decisions

Use a pool of blocks with physical ID and reference count, an allocator-owned mapping from request ID to ordered block IDs, and a deque of free IDs. Logical order matters even when IDs are scattered. Allocate from the left and append released IDs in reverse logical order. This prepares for retaining earlier prefix blocks longer. APC-off decision parity alone cannot establish eviction order.

Use `can_reserve`, `reserve`, `release` and read-only observations such as `get_block_ids` and `num_free_blocks`. For APC off, compute additional blocks as `ceil((num_computed_tokens + scheduled_tokens) / block_size) - len(current_table)`. Check the whole reservation before mutating anything. Reserve before advancing progress once, as in [V1Scheduler](../../simulator/replica_scheduler.py). Avoid a second cached-token counter that can drift on reset.

With APC disabled, each allocated block has one owner. A zero-reference block returns to the free queue exactly once. Phase 08 must distinguish availability from validity. A free block may still be discoverable by prefix lookup until overwritten. This is why physical identity and references are useful before sharing is enabled.

## Pressure behavior to check against the capture

The [pinned FCFS scheduler](https://github.com/vllm-project/vllm/blob/42172ad18fbc22c89d0063184e4570cc84186e16/vllm/v1/core/sched/scheduler.py) informed these expectations. Phase 06 verified ample capacity only.

- When a running request cannot grow, remove a whole victim from the running tail, release its blocks, reset computed progress and prepend it to waiting. Retry as needed while the candidate remains running. Removing C then B from running `[A, B, C]` with waiting `[D, E]` yields waiting `[B, C, D, E]`. Skip waiting admission during a call with preemption.
- A blocked head waiter stops admission. It cannot displace running work or be bypassed by a smaller waiter in this control.
- **Open edge case.** A candidate can itself become the victim. Stop retrying that candidate in the current call. Check the pinned engine's configuration validation and behavior for an impossible sequence before choosing a simulator diagnostic. The existing empty-dispatch stall check may miss repeated successful chunks followed by resets. Distinguish permanent infeasibility from temporary contention. A local safeguard is separate from reference parity.
- **Open capture choices.** Select a workload and effective block limit that permit individual completion while forcing contention. Confirm preemption and resumption in the trace. The Phase 05 smoke runner alone cannot establish these transitions. The new capture commands in the build are proposed interfaces.

## Recomputation and emission

The [V1 request](../../simulator/models.py) retains prompt length, target length, generated count and first-token time. This CPU control models counts. Preemption discards KV for the prompt and previously processed outputs together. Preserve the known sequence length and reset only computational progress among the token counters.

Worked expectation from the design discussion, with a target above five outputs and a 32-token budget. Before preemption, 64 prompt tokens plus five outputs give 69 known tokens, of which 68 have been computed. The fifth output has been emitted but has yet to be processed.

| Boundary | Scheduled | Computed after step | Outputs after step |
|---|---:|---:|---:|
| Immediately after preemption | — | 0 | 5 |
| First resumed step | 32 | 32 | 5 |
| Second resumed step | 32 | 64 | 5 |
| Third resumed step | 5 | 69 | 6 |

Only 68 of the 69 scheduled tokens repeat earlier work. Track the preemption boundary when comparing recomputation so the first computation of output five is counted separately. The [Phase 06 emission rule](../build/phase-06-v1-fcfs-replay.md) already waits for `prompt_tokens + output_before`. Reaching 64 alone must never emit output six or overwrite the original first-token timestamp. Use direct observations because [legacy metrics remain incompatible](phase-06-v1-fcfs-replay-context.md).

## Capture and replay constraints

- The [pressure capture](../../.venv/phase-07-modal/pressure/manifest.json) used a three-block override and observed two initially free blocks. The [simulator capacity diagnostic](../../simulator/simulator.py) rejects V1 workloads with any request whose prompt plus target outputs minus one exceeds the total usable token capacity. This is a local diagnostic. The reference engine's behavior for an individually infeasible request remains unverified.
- The [development collector](../phase-07-helper/capture_v1.py) loads and validates the Phase 02 CSV locally, records its SHA-256 digest and sends parsed rows to the container. A monotonic clock starts after engine initialization. The collector waits through idle gaps and records each call's ordered enqueue group. The [CPU replay](../phase-06-helper/verify_v1.py) uses those groups and effective capture limits with a fixed-duration predictor. Capture overhead can change groups in a new run.
- Modal's `A100-80GB` selector returned an A100 80 GB PCIe device on one development attempt. The collector rejected it before model loading because the reference requires an SXM4. Retrying the same selector obtained the required device. Keep the runtime device check on future captures.
- The [development manifest](../../.venv/phase-07-modal/development/manifest.json) records 7,499 usable blocks with a 2,048-token budget and 128 sequence slots. The matching development trace has zero preemptions. Use the constrained pressure capture for evidence of preemption and resumption.
