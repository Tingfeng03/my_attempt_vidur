# Phase 08 context — V1 automatic prefix caching

The user authorized the [Phase 08 build](../build/phase-08-v1-automatic-prefix-caching.md) on 2026-12-21 with “begin phase 08 implementation”. This supersedes the draft's pending approval notice. Begin with 08.1 under the guided implementation rules in [AGENTS.md](../../AGENTS.md).

## Free queue integration

The [Phase 07 allocator](../../simulator/kv_cache.py) already stores one physical object per ID in `_blocks`. Use those same objects for queue links so a cached hit can locate its queue node directly. Keep request tables and `get_free_block_ids()` in terms of IDs. This preserves the observations used by the [replay harness](../phase-06-helper/verify_v1.py) while replacing the [Phase 07 deque](phase-07-v1-kv-cache-and-preemption-context.md). The [Phase 07 closeout](../build-log.md) establishes reverse release and unchanged free order after failed reservation as regression checks.
