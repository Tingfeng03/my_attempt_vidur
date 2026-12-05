# Phase 02 context — Run a 1,000-request workload locally

## Scope decision

- On 2026-12-05 the user prioritized a workable simulator that completes at least 1,000 requests in one run, approved the roadmap, and requested the Phase 02 build revision. This supersedes the four-policy comparison authorized on 2026-11-02. The dedicated two-request Modal experiment was dropped so Phase 02 can establish the workload input and exercise the simulator at the target scale. The revised build uses the existing scheduler and allocator. [Revised build](../build/phase-02-baseline-scheduling-and-workloads.md) · [Original authorization](../build-log.md#2026-11-02-1311-myt-utc0800--phase-02-authorization-and-guided-start)
- The user chose a standalone verification harness to exercise the existing simulator through its Python API. The harness is the Phase 02 acceptance entry point. Its CSV is the shared input for future replay, and its runner provides a baseline check for changes in Phase 03. [Verification command](../build/phase-02-baseline-scheduling-and-workloads.md#planned-verification-and-acceptance)

## Findings and handoff constraints

- File order is part of the workload contract because the current scheduler uses input order to break arrival ties. Preserve request identity and that ordering through ingestion so later replays can distinguish input drift from scheduler differences. Use fresh request and simulator state for each replay because the simulator retains completed requests across runs on the same instance. [Scheduler](../../simulator/replica_scheduler.py) · [Phase 01 context](phase-01-multi-request-continuous-batching-context.md)
- The development KV quota establishes a workable local run. Phase 03 still needs to measure the effective block capacity of the pinned vLLM configuration and use it for comparison. [Cycle roadmap](../../PLANS.md#phase-03--match-vllm-scheduling-and-kv-cache-behavior-under-load)
