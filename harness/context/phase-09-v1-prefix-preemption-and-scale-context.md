# Phase 09 context — V1 prefix caching under preemption and at scale

The user approved the [revised build](../build/phase-09-v1-prefix-preemption-and-scale.md) on 2026-12-30 after review of the focused increments, rejected readmission and integrated simulator check. The build includes the mandatory heterogeneous stress run agreed during planning. The [roadmap](../../PLANS.md#v1-fcfs-baseline) currently lists only the two earlier Phase 09 checks. Keep rare transitions in focused fixtures so stress capacity need not be tuned to produce every edge case simultaneously.

## Evidence boundaries

The [Phase 08 replay](../phase-08-helper/replay_v1.py#L96) uses the first admission's reuse value per request. Distinguish each subsequent admission by scheduler call when assessing resumed hits. The [prior context](phase-08-v1-automatic-prefix-caching-context.md) explains the separate prompt-only lookup question.

**Open question for integration.** [Simulator.run()](../../simulator/simulator.py#L42) retries a batchless decision when it reports preemptions. [The V1 adapter](../../simulator/simulator.py#L218) returns only the batch. Whether a valid pressure fixture can leave runnable work without a batch or future event remains unverified. Establish reachability before proposing a change. Direct scheduler replay cannot settle event-loop behavior.

## Pressure replay decisions

- [Pressure fixture definitions](../phase-09-helper/pressure_fixtures.py) freeze enqueue calls independently of step duration. The [Phase 09 collector](../phase-09-helper/capture_v1.py) reuses the pinned Phase 08 environment and records releases and evictions inside scheduling. A selected request can immediately reclaim an ID freed by a victim. Boundary snapshots alone can undercount the release.
- [Prefix admission lookup](../../simulator/kv_cache.py) uses the known prompt and emitted IDs, with the final known token reserved for computation. The pinned [KV cache manager](https://github.com/vllm-project/vllm/blob/42172ad18fbc22c89d0063184e4570cc84186e16/vllm/v1/core/kv_cache_manager.py#L157-L182) bases the cap on total request tokens. The [CPU regression](../../tests/test_phase_09_pressure.py) checks both generated-token eligibility and the cutoff at an exact block boundary.
- The [integrated fixture](../phase-09-helper/verify_pressure.py) uses shared-release arrivals and one-second batches. Its CPU dry run did not exercise the batchless preemption retry. Preserve this limitation when interpreting the event-loop check.
