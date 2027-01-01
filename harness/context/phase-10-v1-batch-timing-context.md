# Phase 10 — V1 batch timing

[Approved build](../build/phase-10-v1-batch-timing.md) · [Phase 09 handoff](phase-09-v1-prefix-preemption-and-scale-context.md)

## Replaying intake for the diagnostic pass

The [Phase 09 collector](../phase-09-helper/capture_v1.py#L22) delegates to [Phase 08 capture_trace](../phase-08-helper/capture_v1.py#L172). Its `enqueue_groups` argument admits another group only after the engine drains. In contrast, the [unrelated development trace](../../.venv/phase-09-modal/prefix-development/unrelated/decisions.jsonl) admits IDs 1–20 on call 1 and 21–25 on call 2 while request 1 is decoding. Call 3 admits nobody. Waiting for a drain would change the batch being measured.

Use the timing pass's one-based call numbers and ordered arrival IDs for diagnostic replay. The existing `arrivals_by_call` path takes counts and consumes workload rows in order, so check the IDs against that order before deriving counts. Preserve calls with no arrivals and the original call numbers of batchless steps through comparison. Replaying by elapsed time would let diagnostic overhead change intake.

## Measurement and overhead protocol

The [timing loop](../phase-10-helper/timed_workload.py) buffers ordered scheduler selections inside `engine.step()` and records outputs outside the measured interval. The diagnostic pass uses the same intake by call number and associates CUDA events with that call before synchronizing. Batchless calls keep their wall duration and have no scored active-step or CUDA forward duration. The difference between the two timing boundaries is signed because each comes from a separate pass.

The [measurement check](../phase-10-helper/capture_v1.py) defaults to the first 64 requests from each Phase 09 development cohort. Each cohort warms its engine and uses the timed pass's call-by-call intake for all six overhead trials. This keeps work comparable when instrumentation changes elapsed time. After each drain, it verifies that APC reset leaves zero hashed blocks and the full usable capacity free. Physical free-list order can change after a drain. The 2% gate applies separately to each cohort.

The [pinned A100 measurement check](https://modal.com/apps/brendansong04/main/ap-nLehOlt9B44gH11Yjxk1t3) verified both cohorts. The [unrelated manifest](../../.venv/phase-10-modal/measurement-check-2/unrelated/manifest.json) and [shared-system manifest](../../.venv/phase-10-modal/measurement-check-2/shared-system/manifest.json) contain the paired measurements and drain checks. Neither cohort exercised a batchless call on the GPU. The [CPU regression](../../tests/test_phase_10_timing.py) verifies that a batchless call between two forwards preserves the event-to-call mapping.

For workload reproduction from those two saved manifests, use `fixture.seed` (9). The top-level `seed` (8) came from the Phase 08 reference defaults. Review regenerated both workloads with seed 9 and matched their saved contents and digests. The [Phase 10 collector](../phase-10-helper/capture_v1.py) now records the fixture seed at both locations.
