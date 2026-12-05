# Phase 02 context — Run a 1,000-request workload locally

## Scope decision

- On 2026-12-05 the user prioritized a workable simulator that completes at least 1,000 requests in one run, approved the roadmap, and requested the Phase 02 build revision. This supersedes the four-policy comparison authorized on 2026-11-02. The dedicated two-request Modal experiment was dropped so Phase 02 can establish the workload input and exercise the simulator at the target scale. The revised build uses the existing scheduler and allocator. [Revised build](../build/phase-02-baseline-scheduling-and-workloads.md) · [Original authorization](../build-log.md#2026-11-02-1311-myt-utc0800--phase-02-authorization-and-guided-start)

## Findings and handoff constraints

- An in-memory pilot during the build revision showed that the existing simulator and bundled predictor can drain the proposed development workload with the selected local KV quota. The first burst exercised both batching and queueing. The pilot supports the workload choice. CSV ingestion, the CLI, and the full per-request and resource checks still require verification through the planned entry point. [Development workload and planned checks](../build/phase-02-baseline-scheduling-and-workloads.md#development-workload)
- File order is part of the workload contract because the current scheduler uses input order to break arrival ties. Preserve request identity and that ordering through ingestion so later replays can distinguish input drift from scheduler differences. Use fresh request and simulator state for each replay because the simulator retains completed requests across runs on the same instance. [Scheduler](../../simulator/replica_scheduler.py) · [Phase 01 context](phase-01-multi-request-continuous-batching-context.md)
- The development KV quota establishes a workable local run. Phase 03 still needs to measure the effective block capacity of the pinned vLLM configuration and use it for comparison. [Cycle roadmap](../../PLANS.md#phase-03--match-vllm-scheduling-and-kv-cache-behavior-under-load)

## Open item

- The latest approval covers the roadmap and build-plan revision. Authorization to start implementation under the revised scope is pending. [Phase 02 build](../build/phase-02-baseline-scheduling-and-workloads.md)
