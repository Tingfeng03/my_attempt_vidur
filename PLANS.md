# Inference simulator validation roadmap

The goal of this cycle is a CPU-runnable, single-replica inference simulator that accepts a workload of **at least 1,000 requests in one run**, schedules overlapping requests, and drains the queue. The final demonstration replays a held-out workload of that size against vLLM on Modal and reports how closely the simulator predicts latency and throughput. Vidur's operator profiles supply the initial batch-time estimates.

## Starting point and scope

Phases 00 and 01 established the predictor integration and a deterministic single-replica event loop. Phase 01 already handles arrivals during a batch, first-token generation at final prefill, block allocation and release, and request and batch observations. Its arrival-ordered scheduler can mix a new prefill with a returning decode. Keep that behavior available as a regression case. [Phase 01 plan](harness/build/phase-01-multi-request-continuous-batching.md) · [Phase 01 context](harness/context/phase-01-multi-request-continuous-batching-context.md)

Phases 02–04 below are proposed. The existing Phase 02 was authorized to compare four scheduling policies. Its recorded work covers planning and starting checks. This roadmap proposes replacing that scope with workload input and a working run at the target scale. The simulator's batch limits still apply to each scheduling step. [Existing Phase 02 build](harness/build/phase-02-baseline-scheduling-and-workloads.md) · [Build log](harness/build-log.md)

## Phase 02 — Run a 1,000-request workload locally

**Deliverable.** One documented CLI command accepts a workload file and runs the existing scheduler, allocator, and Vidur-based predictor. Each row supplies a unique request ID, arrival offset, prompt length, and output length. File order breaks arrival ties.

- Supply a reproducible development workload with mixed prompt and output lengths, staggered arrivals, and bursts that produce both multi-request batches and waiting requests. Use a feasible cache capacity and record it with the workload.
- Report submitted and completed counts, generated tokens, simulated duration, output tokens per second, and actual CPU-run wall time. Make detailed batch output selectable so the ordinary command produces a readable summary.
- **Acceptance.** A fresh run completes at least 1,000 distinct requests exactly once. Each produces its specified output count, every batch respects its limits, the queue drains, and all request-owned KV blocks are released. Record the command, workload, configuration, and observed runtime. Keep the Phase 01 regressions passing.

## Phase 03 — Match vLLM scheduling and KV-cache behavior under load

**Deliverable.** A vLLM reference run on Modal and a simulator mode that reproduces the engine's scheduling and KV decisions. Reuse the Phase 02 workload and its replay format.

- Pin Llama 2 7B, one Modal `A100-80GB`, one sequence per request, the cache block size used by the profiles, and a runnable vLLM release. Version `0.6.4.post1` is the initial candidate. Record the model revision, software image, precision, backend, token and sequence limits, and effective cache capacity. Disable prefix caching, chunked prefill, and speculative decoding. [Modal GPU selection](https://modal.com/docs/guide/gpu#a100-gpus) · [vLLM engine arguments](https://docs.vllm.ai/en/v0.6.4.post1/models/engine_args.html)
- Capture scheduling decisions from the development run where waiting prefills compete with decodes, a batch limit binds, or block growth and release change which requests fit. Replay the same arrival eligibility at those steps to isolate policy differences from timing error.
- Use a constrained-capacity replay to verify preemption and recomputation under pressure. Check which request releases blocks, when it resumes, and how much work it repeats. Recomputed tokens must not inflate the generated-output count.

**Acceptance.** With matching state and eligible arrivals, the selected request IDs, scheduled token counts, per-request blocks held, and preemption and completion decisions agree exactly on the captured cases. The simulator also completes the full development workload in reference mode and recovers its starting free-block count.

## Phase 04 — Validate the complete simulator on a held-out workload

**Deliverable.** A reproducible comparison of the local simulator and warmed vLLM on an independent workload of **at least 1,000 requests**.

- First check the predictor against measured prefill and decode batches from the development run. Compare like timing boundaries and record the original error. Use development data for any calibration. Agree on numerical tolerances and repeat counts using the intended accuracy and variation between warm runs before scoring the held-out trace. [Predictor assumptions](README.md#predictor) · [Vidur](https://github.com/microsoft/vidur)
- Give vLLM tokenized prompts of the declared lengths and enforce each requested output length. Replay actual engine queue-arrival offsets in the simulator. Let the simulator form its own batches using predicted durations. Compare median and p95 time to first token, inter-token gaps, end-to-end latency, and output tokens per second over the same first-arrival-to-last-completion interval.
- **Cycle acceptance.** Both systems complete every request with matching per-request output counts. The simulator respects its resource limits, releases all request-owned cache, and meets the agreed performance tolerances. Publish the workload, commands, configuration, measured errors, run-to-run variation, and local wall time. For a miss, use the Phase 03 decision traces and measured batch times to identify the first divergence.

Prefix reuse, chunked prefill, alternative policy comparisons, multi-replica serving, and multi-GPU execution are deferred. Preemption and recomputation under ordinary cache pressure are part of this cycle because they affect which request runs and how much GPU work it consumes.
