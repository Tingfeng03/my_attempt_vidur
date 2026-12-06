# Phase 03 context — Match vLLM scheduling and KV-cache behavior

## Decisions that govern implementation

- The user chose to capture the Modal reference before simulator implementation and authorized Phase 03 after reviewing the victim, arrival eligibility, and container startup requirements. The [phase build](../build/phase-03-vllm-scheduling-and-kv-cache.md) owns the approved scope and acceptance checks. Application implementation is human-led under [repository guidelines](../../AGENTS.md).
- The pinned scheduler returns a preemption count, and its waiting-queue reinsertion can reverse eviction order. The capture therefore observes the recompute hook directly. Preserve the stable CSV request ID through the hook and cache snapshots. This is necessary to distinguish equally sized preemption events with different victims. [Pinned scheduler](https://github.com/vllm-project/vllm/blob/v0.6.4.post1/vllm/core/scheduler.py)
- Queue eligibility at the scheduler-call boundary is the input for parity replay. A faster batch can change which arrivals are eligible, so wall-clock offsets alone cannot establish a policy mismatch. Retain the actual enqueue offsets for the timing comparisons in Phase 04. [Roadmap](../../PLANS.md#phase-04--validate-the-complete-simulator-on-a-held-out-workload)
- Clearing the container's server entrypoint allowed the image to build, but Modal rejected the function because it could not identify a Python interpreter. Linking `python` to the image's existing `python3` resolved startup and kept vLLM on the interpreter bundled in the image. Carry the compatibility step into the reference runner. [GPU preflight evidence](../build-log.md#2026-12-06-1114-myt-utc0800--phase-03-synthetic-gpu-preflight)

## Reference configuration

- The pinned model and tokenizer loaded through the workspace secret. The two-request smoke observed 7,414 effective blocks with no override on an A100-SXM4-80GB. Record capacity again when capturing the development workload so parity uses the capacity observed for that capture. [Reference smoke evidence](../build-log.md#2026-12-06-1208-myt-utc0800--phase-03-pinned-llama-2-smoke)
