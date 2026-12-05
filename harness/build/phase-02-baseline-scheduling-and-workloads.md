# Phase 02 — Run a 1,000-request workload locally

The user approved the cycle roadmap on 2026-12-05 and chose the standalone harness as the Phase 02 acceptance command. This build replaces the four-policy comparison scope authorized on 2026-11-02. The [build log](../build-log.md) records the original start and the closeout evidence.

## Objective

Run at least 1,000 distinct requests through the single-replica simulator on a CPU with the existing Vidur-based predictor. The standalone verification command loads the development CSV, runs it to completion, and reports the result. Phase 03 can reuse the CSV for vLLM replay. [Cycle roadmap](../../PLANS.md#phase-02--run-a-1000-request-workload-locally)

## Workload input and verification harness

- Use a UTF-8 CSV with the header `request_id,arrival_seconds,prompt_tokens,output_tokens`. The file holds one request per row. IDs are unique integers, arrival offsets are finite and nonnegative, and both token counts are positive integers with a combined limit of 4,096. Preserve file order so the simulator can break ties between equal arrival offsets.
- The [CSV loader](../phase-02-helper/csv_workload.py) creates fresh requests and reports malformed headers or rows with the path and, for rows, the line number. The [runner](../phase-02-helper/verify_phase_02_workload.py) checks the fixture's request and output totals before training. The simulator validates request values before scheduling.
- The runner uses the bundled profiles and 4,096 KV blocks of 16 tokens each. It checks the current scheduler limits of 128 requests and 4,096 scheduled tokens per batch. A failed run exits with an error. The summary reports throughput after successful verification.

## Development workload

The [generator](../phase-02-helper/generate_phase_02_workload.py) writes the [development CSV](../../data/workloads/phase-02-development.csv). Regenerate it from the repository root with the command in the verification section.

| Parameter | Value |
|---|---|
| Requests | 1,000, with IDs 1 through 1,000 in file order |
| Arrivals | 40 groups of 25, spaced 1 simulated second apart starting at zero. The first 20 in each group arrive together. The remaining five arrive 20, 40, 60, 80, and 100 ms later. |
| Prompt and output lengths | Cycle through (128, 8), (256, 16), (512, 24), and (768, 32) in file order. |
| Expected output | 20,000 generated tokens |
| KV capacity for the run | 4,096 blocks of 16 tokens |

The first burst offers 8,320 prompt tokens to a scheduler with a 4,096-token batch budget. This is a direct check that the run exercises both batching and queueing. The KV capacity is a local configuration. Phase 03 will use the effective capacity observed in its pinned vLLM configuration.

## Behavior and measurements

- Reuse the existing event loop, scheduler, KV allocator, and predictor. The scheduler selects work at batch boundaries using arrival order and file order to break ties, skipping requests that do not fit. Full prefill produces the first output token. Decode processes one token per selected step. Completion releases the request's blocks. [Phase 01 build](phase-01-multi-request-continuous-batching.md) · [Predictor assumptions](../../README.md#predictor)
- The summary reports submitted and completed requests, generated output tokens, checked batches, requests queued after the first batch, peak and remaining KV blocks, simulated duration and throughput, and local wall time. Wall time includes workload loading, predictor fitting, simulation, and verification.
- The development workload supplies exact counts and resource invariants for verification. Phase 03 covers vLLM scheduling and KV parity, including preemption and recomputation. Phase 04 covers timing calibration, inter-token gaps, and a held-out comparison. Prefix caching, chunked prefill, alternative policies, and multiple replicas are deferred per the [roadmap](../../PLANS.md).

## Implementation sequence

1. **Generate and load the CSV.** Verify byte-for-byte regeneration, fresh request objects, file order, and malformed input handling.
2. **Run at scale.** Verify completed IDs and per-request output counts against the file. Check batching, queueing, and scheduler limits. Verify cache usage after each reservation, then check that the event queue, active batch, waiting queue, and allocator are empty at drain.
3. **Document and review.** Run the existing tests and built-in scenarios. Record the workload, command, configuration, simulated duration, and wall time from the predictor-backed run.

## Planned verification and acceptance

Run from the repository root.

```powershell
.\.venv\Scripts\python.exe -B harness/phase-02-helper/generate_phase_02_workload.py
.\.venv\Scripts\python.exe -B harness/phase-02-helper/verify_phase_02_workload.py
.\.venv\Scripts\python.exe -B -m unittest discover -s tests
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p test_simulator.py -k exhausted_cache
.\.venv\Scripts\python.exe -B -m simulator
.\.venv\Scripts\python.exe -B -m simulator --scenario simultaneous
.\.venv\Scripts\python.exe -B -m simulator --scenario staggered
git diff --check
```

- The documented workload command succeeds on a CPU with the bundled profiles and completes all 1,000 requests exactly once. Each generates its specified output length. The total is 20,000 output tokens.
- The batch, queue, and KV checks pass. Direct loader checks cover malformed headers and invalid row fields. The existing simulator test covers a deliberate capacity stall. The Phase 01 regressions pass.
- The summary distinguishes simulated time from measured wall time and gives enough information to reproduce the run. Observed verification and any remaining limitations go in the [build log](../build-log.md). Review the results before closing the phase and use the same CSV contract for the Phase 03 handoff.
