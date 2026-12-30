# Phase 08 context — V1 automatic prefix caching

The user authorized the [Phase 08 build](../build/phase-08-v1-automatic-prefix-caching.md) on 2026-12-21 with “begin phase 08 implementation”. This supersedes the draft's pending approval notice. Begin with 08.1 under the guided implementation rules in [AGENTS.md](../../AGENTS.md).

## Free queue integration

The [Phase 07 allocator](../../simulator/kv_cache.py) already stores one physical object per ID in `_blocks`. Use those same objects for queue links so a cached hit can locate its queue node directly. Keep request tables and `get_free_block_ids()` in terms of IDs. This preserves the observations used by the [replay harness](../phase-06-helper/verify_v1.py) while replacing the [Phase 07 deque](phase-07-v1-kv-cache-and-preemption-context.md). The [Phase 07 closeout](../build-log.md) establishes reverse release and unchanged free order after failed reservation as regression checks.

## Token identity and replay

The [fixture generator](../../simulator/prefix_fixtures.py) assigns unique suffix markers in input order within one call. Generate the full group once before splitting into enqueue batches. Restarting the same seed per batch can introduce unintended matches. Reuse the resulting IDs across both APC settings and CPU and Modal runs. The [fixture tests](../../tests/test_prefix_fixtures.py) cover prompt-only overlap.

The [simulator](../../simulator/simulator.py) obtains each APC output ID at batch completion using the request ID and zero-based output index. The [scheduler](../../simulator/replica_scheduler.py) validates all emitting requests before updating any output history. Partial prefill needs no ID. Preserve emitted IDs across preemption because recomputation can span generated tokens. A later scheduling step processes the emitted token. Only then can it complete a cacheable block. The [allocator](../../simulator/kv_cache.py) extends the chain using the preceding physical block's hash and the newly completed logical blocks.

The [collector](../phase-08-helper/capture_v1.py) records cumulative output changes as per-step IDs. The [replay](../phase-08-helper/replay_v1.py) supplies those IDs at completion, so it checks emission timing and storage using reference token content. It maps physical IDs by initial free-queue position after warm-up and derives reference ownership from the captured request tables. Phase 09 will need to revisit prompt-only admission lookup when a preempted request already has generated tokens. The Phase 08 sharing workload deliberately drains each enqueue group before starting the next one.

## Waiting admission

The [scheduler](../../simulator/replica_scheduler.py) calls [get_computed_blocks](../../simulator/kv_cache.py) during APC-enabled waiting admission. It raises ValueError for missing prompt IDs because equal lengths cannot establish shared content. Count-only controls explicitly disable APC in the [replay harness](../phase-06-helper/verify_v1.py).

Reservation receives newly discovered hits before the scheduler credits them to request progress. This lets the allocator count free cached hits against capacity and leaves progress intact on rejection. For replay, computed_before includes reused tokens and the batch token count covers only new work. Use this boundary when identifying newly filled blocks in [08.6](../build/phase-08-v1-automatic-prefix-caching.md).
