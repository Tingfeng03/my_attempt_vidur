# Phase 09 context — V1 prefix caching under preemption and at scale

The user approved the [revised build](../build/phase-09-v1-prefix-preemption-and-scale.md) on 2026-12-30 after review of the focused increments, rejected readmission and integrated simulator check. The build includes the mandatory heterogeneous stress run agreed during planning. The [roadmap](../../PLANS.md#v1-fcfs-baseline) currently lists only the two earlier Phase 09 checks. Keep rare transitions in focused fixtures so stress capacity need not be tuned to produce every edge case simultaneously.

## Evidence boundaries

The [Phase 08 replay](../phase-08-helper/replay_v1.py#L96) uses the first admission's reuse value per request. Distinguish each subsequent admission by scheduler call when assessing resumed hits. The [prior context](phase-08-v1-automatic-prefix-caching-context.md) explains the separate prompt-only lookup question.

**Open question for integration.** [Simulator.run()](../../simulator/simulator.py#L42) retries a batchless decision when it reports preemptions. [The V1 adapter](../../simulator/simulator.py#L218) returns only the batch. Whether a valid pressure fixture can leave runnable work without a batch or future event remains unverified. Establish reachability before proposing a change. Direct scheduler replay cannot settle event-loop behavior.

## Pressure replay decisions

- [Pressure fixture definitions](../phase-09-helper/pressure_fixtures.py) freeze enqueue calls independently of step duration. The [Phase 09 collector](../phase-09-helper/capture_v1.py) reuses the pinned Phase 08 environment and records releases and evictions inside scheduling. A selected request can immediately reclaim an ID freed by a victim. Boundary snapshots alone can undercount the release.
- [Prefix admission lookup](../../simulator/kv_cache.py) uses the known prompt and emitted IDs, with the final known token reserved for computation. The pinned [KV cache manager](https://github.com/vllm-project/vllm/blob/42172ad18fbc22c89d0063184e4570cc84186e16/vllm/v1/core/kv_cache_manager.py#L157-L182) bases the cap on total request tokens. The [CPU regression](../../tests/test_phase_09_pressure.py) checks both generated-token eligibility and the cutoff at an exact block boundary.
- The [integrated fixture](../phase-09-helper/verify_pressure.py) uses shared-release arrivals and one-second batches. Its CPU dry run did not exercise the batchless preemption retry. Preserve this limitation when interpreting the event-loop check.

## Development workload decisions

- The [development generator](../phase-09-helper/development_fixtures.py) assigns each prompt-length bucket across all eight shared-system groups using a seeded shuffle. Grouping by request ID modulo eight would tie each group to one length because the source CSV cycles through four prompt lengths. Group assignment changes only prompt content. The source order and arrival offsets remain those of the Phase 02 CSV.
- Shared-system groups have a 64-token prefix. Long-prefix groups repeat 96, 192, 384, or 512 tokens in four groups per prompt length. Every shared prefix leaves a unique first suffix token per member. The overlap audit compares tokens directly and stores group depths and sizes in each capture manifest.
- The development collector uses the engine's normal capacity and the Phase 07 development limits. Both the profiled capacity and observed enqueue groups can differ between runs. Read both from each capture. Replay derives reference counts from vLLM's request tables and compares them to observed CPU pool counts. Trace files are read per call so the verifier need not hold three full cache snapshots per call in memory.
- The [shared replay](../phase-09-helper/verify_pressure.py) resolves trace names by request ID. The Phase 02 CSV starts at ID 1, so indexing names by request ID would shift every observed queue entry relative to the reference. The first unrelated replay exposed this before scheduling on call 1.

## Stress workload decisions

- The [stress generator](../phase-09-helper/stress_fixture.py) freezes the 1,000 Phase 02 rows with seed 93 and workload digest `085f5c36472f88f5a8dd0e703a86f0abe5587938258d5739cf605daf561a7648`. It assigns identities in 20-row tiles so short bursts and interleaved returns occur at the original arrival offsets. Each tile contains four unrelated, six system, six hierarchical, and four long-prefix prompts. Independent token checks and per-group return gaps are preserved in the capture manifest.
- Hierarchical prompts share 64 tokens across branches and 101 or 117 within a branch. Long-repeat prefixes use 99, 195, 387, or 509 tokens by prompt length. Distinct suffix tokens and exact token-overlap checks ensure that any extra partial block must be computed. A reported partial hit reuses fewer than the maximum number of complete blocks eligible at that admission. Resumptions with reuse and with recomputation can overlap.
- The collector tries 512 and 256 usable physical blocks with the frozen workload. It records counts and first witness calls before CPU comparison and selects the largest capacity that completes and drains the workload with all four coverage events. Use the [trial selection](../../.venv/phase-09-modal/prefix-stress/selection.json) and per-capacity manifests to recover the recorded evidence.
- Both pinned capacities qualified. The collector froze 512 usable blocks for CPU replay under the largest-qualifying-capacity rule. Neither trial observed a preemption on a call with no selected work. The event-loop question above remains open.
