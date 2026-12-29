# Phase 08 context — V1 automatic prefix caching

The user authorized the [Phase 08 build](../build/phase-08-v1-automatic-prefix-caching.md) on 2026-12-21 with “begin phase 08 implementation”. This supersedes the draft's pending approval notice. Begin with 08.1 under the guided implementation rules in [AGENTS.md](../../AGENTS.md).

## Free queue integration

The [Phase 07 allocator](../../simulator/kv_cache.py) already stores one physical object per ID in `_blocks`. Use those same objects for queue links so a cached hit can locate its queue node directly. Keep request tables and `get_free_block_ids()` in terms of IDs. This preserves the observations used by the [replay harness](../phase-06-helper/verify_v1.py) while replacing the [Phase 07 deque](phase-07-v1-kv-cache-and-preemption-context.md). The [Phase 07 closeout](../build-log.md) establishes reverse release and unchanged free order after failed reservation as regression checks.

## Token identity and replay

The [fixture generator](../../simulator/prefix_fixtures.py) assigns unique suffix markers in input order within one call. Generate the full group once before splitting into enqueue batches. Restarting the same seed per batch can introduce unintended matches. Reuse the resulting IDs across both APC settings and CPU and Modal runs. The [fixture tests](../../tests/test_prefix_fixtures.py) cover prompt-only overlap.

The [hash helper](../../simulator/kv_cache.py) starts a new chain on every call. Supply the known sequence from token zero when extending a partial prompt block with emitted tokens. The [request model](../../simulator/models.py) currently tracks output counts only. How to supply emitted IDs at the execution boundary remains open. See [08.3](../build/phase-08-v1-automatic-prefix-caching.md).

## Waiting admission

The [scheduler](../../simulator/replica_scheduler.py) calls [get_computed_blocks](../../simulator/kv_cache.py) during APC-enabled waiting admission. It raises ValueError for missing prompt IDs because equal lengths cannot establish shared content. Count-only controls explicitly disable APC in the [replay harness](../phase-06-helper/verify_v1.py).

Reservation receives newly discovered hits before the scheduler credits them to request progress. This lets the allocator count free cached hits against capacity and leaves progress intact on rejection. For replay, computed_before includes reused tokens and the batch token count covers only new work. Use this boundary when identifying newly filled blocks in [08.6](../build/phase-08-v1-automatic-prefix-caching.md).
