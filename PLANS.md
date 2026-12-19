# Inference simulator validation roadmap

The goal of this cycle is a CPU-runnable, single-replica inference simulator that accepts a workload of **at least 1,000 requests in one run**, schedules overlapping requests, and drains the queue. The final demonstration replays a held-out workload of that size against vLLM on Modal and reports how closely the simulator predicts latency and throughput. Vidur's operator profiles supply the initial batch-time estimates.

## Starting point and scope

Phases 00 and 01 established the predictor integration and a deterministic single-replica event loop. Phase 01 already handles arrivals during a batch, first-token generation at final prefill, block allocation and release, and request and batch observations. Its arrival-ordered scheduler can mix a new prefill with a returning decode. Keep that behavior available as a regression case. [Phase 01 plan](harness/build/phase-01-multi-request-continuous-batching.md) · [Phase 01 context](harness/context/phase-01-multi-request-continuous-batching-context.md)

The revised Phase 02 establishes a local run at the target scale. Phases 03 and 04 build on that run to compare the simulator with vLLM. [Phase 02 build](harness/build/phase-02-baseline-scheduling-and-workloads.md) · [Build log](harness/build-log.md)

## Phase 02 — Run a 1,000-request workload locally

**Deliverable.** A standalone verification command reads the development CSV and runs the existing scheduler, allocator, and Vidur-based predictor. Each row supplies a unique request ID, arrival offset, prompt length, and output length. File order breaks arrival ties.

- Supply a reproducible development workload with mixed prompt and output lengths, staggered arrivals, and bursts that produce both multi-request batches and waiting requests. Use a feasible cache capacity and record it with the workload.
- Report submitted and completed counts, generated tokens, simulated duration, output tokens per second, peak and remaining KV blocks, and local wall time.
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

## Next cycle — vLLM V1 FCFS and policy comparisons

Use vLLM commit `42172ad18fbc22c89d0063184e4570cc84186e16` with the same model revision on one Modal A100-SXM4-80GB. The FCFS baseline for policy comparisons includes text generation, chunked prefill and automatic prefix caching (APC), with speculation disabled. Keep Phases 05–07 as APC-disabled controls. The accepted seed-406 workload, frozen predictor, and captured results form the legacy regression. [Phase 04 acceptance](harness/build/phase-04-held-out-timing-validation.md)

### V1 FCFS baseline

Run the checks in the order below. For each implementation increment, predict the expected result, run the focused check, implement the behavior it exercises, and rerun the same check. Run the existing unit suite after each increment passes. Use recorded scheduler-call arrivals and a fixed-duration predictor for decision replay so each check exercises scheduling and KV behavior independently of timing.

| Phase and check | Input and implementation | Pass condition |
|---|---|---|
| [05 — Capture the reference](harness/build/phase-05-v1-fcfs-reference.md) | Reuse `manifest.json` and `decisions.jsonl` in `.venv/phase-05-modal/fcfs-smoke/`. Run the Phase 05 Modal command with a fresh output path if the capture needs to be recreated. | The pinned engine fits A's decode and 63 tokens of B's prompt in the same call. B finishes its prompt on a later call. Both requests finish and KV drains. |
| 06 — `smoke` | Replay the four saved calls. Implement persistent prompt progress, the shared prefill and decode token budget, first-token emission, and ordinary KV accounting. | Match ordered selections, scheduled and computed tokens, emissions, completions, and per-request and free-block counts at the recorded boundaries. B emits its first token on call 3. The simulator recovers its starting free blocks. |
| 06 — `queue` | Use an ample-cache fixture with one sequence slot. Admit A first, then enqueue B and C in that order during an A step. Implement running and waiting order and count A's slot until it finishes. | A keeps its slot until completion. B and C wait and are then admitted in enqueue order. The fixture passes independently of the smoke replay. |
| 07 — `blocks` | Design one physical KV block pool for both APC settings. Give each request an ordered block table and track references per physical block. With APC disabled, use the capture's initially free capacity and exercise growth and release. | A request grows from one block to two when computing token 17. Each physical block counts once against capacity. Both Phase 06 checks still pass. |
| 07 — `pressure` | Capture a small FCFS run on Modal with a constrained KV capacity that forces a running request to be preempted and resumed. Implement victim selection, release, requeue and recomputation. | Match the victim, block counts, resume order, recomputed tokens and completions call by call. Preserve prior outputs and first-token time across preemption. |
| 07 — `development` | After the focused pressure check passes, replay the 1,000-request Phase 02 development workload against a V1 Modal capture using its observed capacities and arrival groups. | Match each recorded decision and cache boundary. All 1,000 requests finish at their declared output lengths, the queue drains, and the initial free-block count is restored. |
| 08 — `prefix` | Add `enable_prefix_caching` to the V1 simulator with a default of `True`. Replay unrelated, partially shared and identical prompts against the pinned engine with APC on and off. Charge the step budget for new work. | With APC on, match full-block reuse, including final-token recomputation on an otherwise complete hit. With APC off, verify zero reuse and rerun the Phase 06–07 controls with the flag explicitly disabled. Match computed tokens, first emission and block ownership in both modes. |
| 08 — `sharing` | Exercise concurrent readers, reuse after completion and eviction of cached blocks under allocation pressure. | Releasing one reader preserves blocks held by another. Match the engine's free count, eviction order and subsequent hits or misses. A block with zero references can be both reusable and available for allocation. |
| 09 — `prefix-pressure` | Force FCFS preemption while two requests share a prefix. Replay the victim's resumption before and after cached blocks are reclaimed. | Match physical blocks freed, victim and resume order, reuse, recomputed work and output counts. Distinguish request preemption from cached-block eviction. |
| 09 — `prefix-development` | Run matched-arrival V1 replays with 1,000 requests per sharing scenario. | Match scheduling, cache hits, shared ownership and free capacity at each recorded boundary. All requests finish once at their target lengths, all references are released and the starting free capacity is restored. |
| 10 — Batch timing | Try the frozen predictor first on warmed V1 development batches. Measure uncached and partially cached prefills, pure decode and mixed steps. Preserve the full prior context when estimating attention and count only new computation as scheduled work. Use the whole-batch Vidur estimate as the initial mixed-step fallback. | Median collector slowdown is at most 2%. Record signed and absolute errors by batch type. If development timing misses the gates, fit a V1 correction on development data and verify improvement on reserved runs before freezing it. |
| 11 — Held-out timing | Freeze the APC-enabled configuration, predictor, scoring rules and a fresh 1,000-request workload with controlled prefix sharing. Run three warmed V1 repetitions from the same initial cache state. Replay actual enqueue offsets and let predicted durations determine dispatch. | Exact diagnostic parity, correct outputs and full release of request references. Each independent run meets the Phase 04 gates for TTFT, inter-token gaps, end-to-end latency and output throughput. The legacy seed-406 rescore reproduces the accepted metrics. |

### Reproducible checks and workloads

- Run `python -B harness/phase-06-helper/verify_v1.py --check smoke` or select `queue`. Add each named Phase 07–09 check to that command during its phase. Each check runs independently, exits nonzero on mismatch and reports the first differing call, boundary and field. Keep the Phase 10 and 11 scorers independently runnable. Record commands and capture paths in the phase build files. [Phase 04 timing gates](harness/build/phase-04-held-out-timing-validation.md)
- For APC experiments, pair the existing request lengths and arrival format with deterministic token sequences shared by the simulator and Modal. The repeated token ID in the Phase 05 fixture creates artificial overlap. Use three scenarios with the same length and arrival distributions — unrelated prompts, groups sharing a system prompt, and repeated long prefixes with distinct suffixes. Record the generation seed, workload digest and starting cache state. Reset the prefix cache after engine warm-up for cold-cache comparisons.
- Compare physical block sharing by which requests reference the same block. Record reused prompt tokens, newly computed tokens, preemptions and cache evictions alongside latency and throughput. [Pinned V1 cache manager](https://github.com/vllm-project/vllm/blob/42172ad18fbc22c89d0063184e4570cc84186e16/vllm/v1/core/kv_cache_manager.py#L129-L171)

### Policy comparisons

| Phase | Deliverable | Acceptance gate |
|---|---|---|
| 12 — Evaluate static priority | Pinned priority admission comparison with FCFS | Admit urgent waiters first and verify equal-priority admission order. Qualify pressure independently and record any inconsistent batch as evidence outside the performance sample. |
| 13 — Evaluate shortest-prompt-first | Waiting admission experiment with the verified V1 simulator | Verify shortest-prompt admission and FCFS ties. Report simulated performance and latency by prompt length. |

After FCFS sign-off, run both Phase 12 and Phase 13 across all three sharing scenarios. Use APC enabled for the primary experiment. Repeat each comparison with APC disabled as an ablation study. Record the effective APC setting for every run.

Use waiting contention with ample KV. Start each run with an empty prefix cache and fix arrivals, token sequences, output lengths, class labels and resource limits across paired runs. Let each policy's decisions determine subsequent cache hits.

Compare each policy with FCFS under the same APC setting. Report paired changes in median and p95 TTFT, inter-token gaps, end-to-end latency and output throughput. Compare those changes across APC settings to assess how prefix reuse affects each policy's advantage or cost. Include service-class and prompt-length results and account for reference variability.
