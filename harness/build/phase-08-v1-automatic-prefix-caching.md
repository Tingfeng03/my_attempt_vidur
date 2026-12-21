# Phase 08 — V1 automatic prefix caching

**Draft for review.** Implementation awaits explicit approval. [Roadmap](../../PLANS.md#v1-fcfs-baseline) · [Phase 07 design context](../context/phase-07-v1-kv-cache-and-preemption-context.md) · [Technical closeout evidence](../build-log.md)

## Start here in the implementation chat

Follow [AGENTS.md](../../AGENTS.md). The user writes application code. Teach from the pinned vLLM source, explain the reason for each design choice and ask one prediction at a time. Give hints before solutions. Review the user's changes against observable behavior. Start with **08.1 only** after approval. Preserve existing worktree changes.

Read the roadmap, this plan, prior context and build log. Once authorized and begun, create `harness/context/phase-08-v1-automatic-prefix-caching-context.md` for material decisions and unresolved issues. Keep observed results in the build log under its approval rules. For each increment, identify a meaningful failing behavior, rerun the focused check after implementation and run the unit suite. Missing imports or CLI options alone do not demonstrate the intended failure.

## Goal and boundaries

Reproduce the pinned V1 FCFS scheduler's prefix reuse, token accounting, physical sharing and eviction decisions. Add `enable_prefix_caching` to the V1 simulator, defaulting to `True`. Explicitly disable APC for all Phase 06–07 controls. Preserve the legacy simulator and predictor. Keep one replica, one active batch, full attention, 16-token blocks, chunked prefill, fixed positive simulated step duration, and speculation and asynchronous scheduling disabled.

Phase 09 owns preemption with shared prefixes and 1,000-request APC scenarios. Phases 10–11 own V1 timing and held-out validation. Exclude GPU tensor simulation, alternative policies and additional attention architectures.

## Proposed implementation sequence

### 08.1 — Free queue on CPU

Begin in [kv_cache.py](../../simulator/kv_cache.py). Ask the user to predict queue order, links and count when removing the middle of three free blocks and returning it to the tail. Design a focused check before changing the allocator.

Follow [vLLM's free queue](https://github.com/vllm-project/vllm/blob/42172ad18fbc22c89d0063184e4570cc84186e16/vllm/v1/core/kv_cache_utils.py). Embed previous and next free links in each physical block. Two dummy endpoints simplify unlinking and never count toward capacity. Direct block references permit constant-time removal from any position. Clear both links on removal. Append released blocks at the tail.

Pass empty, singleton, head, middle, tail and repeated removal/reinsertion scenarios. Check forward and backward order, exact count, cleared links and no duplicate membership. Keep the existing allocator behavior with APC off. No GPU run is needed here.

### 08.2 — Physical block pool

Extract physical storage, free queue, reference counts and allocation/release into a single pool shared by both APC settings. Keep ordered request tables and capacity planning in `V1KVCacheAllocator`. Preserve existing observations. Retain reverse release order to favor earlier prefix blocks. A real usable block belongs to the free queue exactly once iff its reference count is zero. Count physical capacity once per block. Recheck Phase 07 growth, failed reservation, release and all five controls before adding reuse.

### 08.3 — Token identity and paired fixtures

Extend [V1Request](../../simulator/models.py) with deterministic token identity for APC. Validate prompt length against supplied IDs. Preserve count-only APC-off fixtures. Decide and document how APC-on requests missing IDs are handled. Never infer equality from equal lengths. Chain each complete block's identity from its parent identity and ordered token IDs. Identical suffixes following different prefixes must miss. Stop lookup at the first missing block.

Use a common seeded token generator for CPU and Modal. Pair unrelated prompts, shared system prompts and repeated long prefixes with distinct suffixes at matched lengths and arrivals. Include identical prompts and boundary cases. Avoid accidental overlap from the Phase 05 repeated-token fixture. Resolve how to identify blocks spanning generated tokens before comparing them. Counts alone cannot prove output content equality. Use controlled IDs for unit cases and record actual emitted IDs when needed for replay, exposing them only after emission.

### 08.4 — Cache registration, lookup and eviction

Follow the [pinned block pool](https://github.com/vllm-project/vllm/blob/42172ad18fbc22c89d0063184e4570cc84186e16/vllm/v1/core/block_pool.py#L51-L94). Map each prefix identity to an ordered collection of physical copies keyed by block ID. Preserve append-only tables during growth. Select the first matching copy. Releasing the last reader leaves valid content discoverable. Reallocating a cached block removes only its old mapping, dropping the identity when its last copy disappears.

Test duplicate copies, eviction of one and then both, misses after an earlier prefix disappears, and hits after completion. Evicting a parent does not invalidate descendant hashes. A missing parent ends contiguous reuse.

### 08.5 — Shared ownership and admission

Lookup must leave ownership and free order unchanged. For ordinary waiting admission, required free capacity equals fresh blocks plus selected hits with zero references. Active hits consume no additional physical capacity. Check capacity before acquiring hits. Remove reclaimed hits from the free queue and increment all selected references before allocating fresh blocks from the head. Release to the tail only on the last reference.

Test a 49-token prompt with two active hits and one free cached hit. It needs two free blocks, including one for prompt token 49. With only the cached block free, admission must fail without changing tables, references, cache mappings or free order. With one additional free block, admission succeeds. Check that releasing one reader preserves the other's blocks.

### 08.6 — Scheduling and emission

Trace [waiting admission](https://github.com/vllm-project/vllm/blob/42172ad18fbc22c89d0063184e4570cc84186e16/vllm/v1/core/sched/scheduler.py#L376-L460), [lookup](https://github.com/vllm-project/vllm/blob/42172ad18fbc22c89d0063184e4570cc84186e16/vllm/v1/core/kv_cache_manager.py#L157-L182) and [allocation](https://github.com/vllm-project/vllm/blob/42172ad18fbc22c89d0063184e4570cc84186e16/vllm/v1/core/kv_cache_manager.py#L254-L302) into [V1Scheduler](../../simulator/replica_scheduler.py). Include hits in prior progress exactly once. Charge only new work against the step budget. Preserve chunking, FCFS and completion semantics.

For a fresh prompt of length L, cap lookup at L − 1 tokens and round down to complete blocks. The last token must run to obtain logits. Register eligible full blocks during successful allocation, including blocks filled by this step. Registration is scheduler metadata. The [pinned FlashAttention path](https://github.com/vllm-project/vllm/blob/42172ad18fbc22c89d0063184e4570cc84186e16/vllm/v1/attention/backends/flash_attn.py#L484-L541) writes layer KV before attention reads it. Confirm same-call reuse with a capture. Emit on batch completion when caught up. Processing that output belongs to a later step.

| Focused case with APC on | Expected behavior to verify |
|---|---|
| Identical cached prompts of length 63, 64, 65 | Reuse 48, 48, 64 and schedule 15, 16, 1 respectively with ample budget |
| First 20 of 48 tokens scheduled | Only the first 16 are eligible at that boundary |
| Two identical 33-token prompts, cold cache, two slots, budget 64 | A schedules 33, B reuses 32 and schedules 1, leaving 30. Both emit once after execution |
| Release B0, B1, B2 in request order reversed, behind B4, B3 | Free order becomes B4, B3, B2, B1, B0. Allocate B4 first |

### 08.7 — Reference captures and replay

Use the [Phase 05 provenance requirements](phase-05-v1-fcfs-reference.md) and [Phase 07 collector](../phase-07-helper/capture_v1.py) as references. Pin commit `42172ad18fbc22c89d0063184e4570cc84186e16`, the same model revision, one verified Modal A100-SXM4-80GB and fixed output lengths. Reset APC after warm-up for cold starts. Record effective flags, backend, limits, initially free capacity, cache state, seed, workload digest and actual enqueue groups. Preserve old captures. Save each new manifest and decision trace under a fresh directory.

Proposed collector interface, to confirm when implemented. Each invocation should produce paired APC-on/off captures in separate subdirectories.

~~~powershell
.\.venv\Scripts\python.exe -X utf8 -B -m modal run harness/phase-08-helper/capture_v1.py --scenario prefix --output-dir .venv/phase-08-modal/prefix
.\.venv\Scripts\python.exe -X utf8 -B -m modal run harness/phase-08-helper/capture_v1.py --scenario sharing --output-dir .venv/phase-08-modal/sharing
~~~

Extend [verify_v1.py](../phase-06-helper/verify_v1.py) with two independent checks. Compare before scheduling, after scheduling and after execution. Derive CPU decisions independently from workload, effective limits and enqueue groups. Compare ownership by which requests share each physical block, allowing different numerical IDs. Report the first differing call, boundary, field, expected and actual values and exit nonzero. Verify diagnostics with an in-memory mismatch.

- **prefix** — Require matching selections, reuse, newly scheduled tokens, computed progress, first emission call, outputs and ownership in both modes. APC off must yield zero reuse. Include the same-call and exact-boundary cases.
- **sharing** — Require concurrent readers, release by one reader, reuse after completion, eviction under constrained allocation and subsequent hit or miss. Match references, free capacity and eviction order. Force reclamation without running-request preemption. Confirm the trace actually exercises each transition.

Require each request to finish once at its declared output length, queues and events to drain, all request references to disappear and initial free capacity to return. Valid cached blocks may remain. Investigate any conflict between the worked expectations and pinned observations before sign-off.

### 08.8 — Planned verification and closeout

Run from the repository root. Configure the five earlier checks explicitly with APC off in the harness.

~~~powershell
.\.venv\Scripts\python.exe -B harness/phase-06-helper/verify_v1.py --check prefix
.\.venv\Scripts\python.exe -B harness/phase-06-helper/verify_v1.py --check sharing
.\.venv\Scripts\python.exe -B harness/phase-06-helper/verify_v1.py --check smoke
.\.venv\Scripts\python.exe -B harness/phase-06-helper/verify_v1.py --check queue
.\.venv\Scripts\python.exe -B harness/phase-06-helper/verify_v1.py --check blocks
.\.venv\Scripts\python.exe -B harness/phase-06-helper/verify_v1.py --check pressure
.\.venv\Scripts\python.exe -B harness/phase-06-helper/verify_v1.py --check development
.\.venv\Scripts\python.exe -B -m unittest discover -s tests
.\.venv\Scripts\python.exe -B harness/phase-02-helper/verify_phase_02_workload.py
.\.venv\Scripts\python.exe -B harness/phase-03-helper/verify_phase_03.py
.\.venv\Scripts\python.exe -B harness/phase-04-helper/refine_timing.py score --csv data/workloads/phase-04-held-out-406.csv --capture artifacts/phase-04/held-out-406 --candidate artifacts/phase-04/frozen-406.json --report .venv/phase08-closeout-legacy-406.json
git diff --check
~~~

Compare the legacy rescore with the accepted seed-406 metrics. Review findings, unresolved limitations and context. Propose evidence for the build log before writing it. Conduct the separate learning review one question at a time. Phase 09 requires separate approval.
