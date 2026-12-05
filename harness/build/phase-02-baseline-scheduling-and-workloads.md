# Phase 02 — Run a 1,000-request workload locally

The user approved the cycle roadmap and requested this revision on 2026-12-05. This build replaces the four-policy comparison scope authorized on 2026-11-02. The [build log](../build-log.md#2026-11-02-1311-myt-utc0800--phase-02-authorization-and-guided-start) records the original start. Implementation of this scope begins after the user approves starting it.

## Objective

Run at least 1,000 distinct requests through the single-replica simulator on a CPU with the existing Vidur-based predictor. Deliver one documented CLI command that reads an explicit workload, runs it to completion, and reports the result. Save the workload in a format that Phase 03 can replay against vLLM. [Cycle roadmap](../../PLANS.md#phase-02--run-a-1000-request-workload-locally)

## Workload input and CLI

- Add `--workload PATH` for a UTF-8 CSV with the header `request_id,arrival_seconds,prompt_tokens,output_tokens`. The file holds one request per row. IDs are unique integers, arrival offsets are finite and nonnegative, and both token counts are positive integers with a combined limit of 4,096. File order breaks ties between equal arrival offsets. Keep the order even when rows are listed out of chronological order.
- Reject missing files, invalid headers or rows, duplicate IDs, and files with zero requests. Report the file path and row number where applicable. Validate before fitting the predictor or scheduling work. Construct fresh request objects on every run.
- Keep the existing built-in scenarios and `--profiling-dir`. Make `--workload` mutually exclusive with an explicit `--scenario`. Add `--kv-blocks N` as a positive integer with the current default of 256. Keep 16 tokens per block and the current per-batch limits of 128 requests and 4,096 scheduled tokens.
- For file workloads, print a compact summary by default and expose per-request and batch detail with `--details`. Retain the current built-in scenario output. On a stall, return a nonzero exit status and show the simulated time and unfinished request count. Compute workload throughput only after a successful drain.

## Development workload

Use `data/workloads/phase-02-development.csv` as the reproducible development input. Store the CSV and document how to regenerate it.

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
- The summary reports submitted and completed requests, generated output tokens, the first-arrival-to-last-completion interval in simulated seconds, output tokens per simulated second, remaining KV allocations, and local wall time. Measure wall time from workload loading through predictor fitting, simulation, and metric calculation. Preserve existing per-request TTFT and latency in detail output.
- The development workload supplies exact counts and resource invariants for verification. Phase 03 covers vLLM scheduling and KV parity, including preemption and recomputation. Phase 04 covers timing calibration, inter-token gaps, and a held-out comparison. Prefix caching, chunked prefill, alternative policies, and multiple replicas are deferred per the [roadmap](../../PLANS.md).

## Implementation sequence

1. **Read and validate the CSV.** Add small checks for valid rows, unsorted input and same-time ties, fresh request state, and invalid inputs. Map validated rows to the existing `Request` model.
2. **Connect the CLI.** Test file loading and option validation through the normal entry point. Use a predictor double for a small exact run that checks both the summary and optional details. Preserve the built-in scenario regressions.
3. **Run at scale.** Check all completed IDs and per-request output counts against the file. Inspect batch records for a multi-request batch, an eligible request whose prefill starts in a later batch, and request and token limit compliance. Verify cache usage stays within capacity throughout the run and the event queue, active batch, waiting queue, and allocator are empty at drain.
4. **Document and review.** Record the workload, command, effective configuration, simulated duration, and wall time from the real-predictor run. If the fixture reveals a stall or runtime issue, diagnose it using the actual trace before proposing a change to the workload, limits, or implementation. The user implements application code with guided review under [AGENTS.md](../../AGENTS.md).

## Planned verification and acceptance

Run from the repository root after implementation.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_request_generator.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_cli.py
.\.venv\Scripts\python.exe -m unittest discover -s tests
.\.venv\Scripts\python.exe -m simulator
.\.venv\Scripts\python.exe -m simulator --scenario simultaneous
.\.venv\Scripts\python.exe -m simulator --scenario staggered
.\.venv\Scripts\python.exe -m simulator --workload data/workloads/phase-02-development.csv --kv-blocks 4096
git diff --check
```

- The documented workload command succeeds on a CPU with the bundled profiles and completes all 1,000 requests exactly once. Each generates its specified output length. The total is 20,000 output tokens.
- The batch, queue, and KV checks in step 3 pass. Invalid workload input and a deliberate capacity stall produce actionable failures. The focused checks and the Phase 01 regressions pass.
- The summary distinguishes simulated time from measured wall time and gives enough information to reproduce the run. Observed verification and any remaining limitations go in the [build log](../build-log.md). Review the results before closing the phase and use the same CSV contract for the Phase 03 handoff.
