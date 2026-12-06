# Phase 04 — Held-out scheduling and timing validation

Compare the CPU simulator with the pinned Phase 03 vLLM engine on a warmed Modal A100-80GB. Reuse the Phase 02 development workload and generate a separate 1,000-request trace with seed 404.

## Capture and calibration

- Run a full development warm-up before each three-run series. Measure actual queue entry and engine-step return times with a lightweight collector. Measure its effect using three alternating collector-on/off pairs on four development cohorts. The median paired slowdown must be at most 2%.
- In a diagnostic pass, feed the timing run’s exact scheduler-call arrival groups. Check cumulative output counts, emitted IDs, and completion flags against the timing pass before using the diagnostic decisions. Collect KV snapshots only in this pass. Measure GPU forward time on development diagnostics and compare it with original predictor estimates.
- Convert cumulative counts to token emissions offline. A one-token increase creates an emission at step return. An unchanged count creates no emission. A decrease or multi-token increase invalidates the run under the pinned engine configuration.
- Fit per-phase duration multipliers on development runs one and two using the median lightweight step duration divided by the original estimate. Select calibration if it reduces the largest threshold-normalized metric error in the third development run. Keep the original on ties. Before freezing, check that each warm reference metric is within half its acceptance limit of the development median.

## Acceptance

- For all three held-out pairs, the diagnostic replay agrees exactly on ordered scheduling and preemption, per-request and free KV blocks at both boundaries, and completions.
- Each independent simulation uses actual queue-entry offsets, the capture’s effective cache capacity, and the frozen predictor to choose its own batches. Both systems complete 1,000 requests once with exact output counts. The simulation respects resource limits and returns to its initial free-block count.
- Each pair meets absolute relative errors of 20% for medians of TTFT, inter-token gaps, and end-to-end latency, 30% for their p95 values, and 10% for output throughput. Pool gaps across individual token intervals and calculate p95 by linear interpolation. Measure throughput from first enqueue to last completion. Preserve the results and diagnose the first differing decision when a target is missed.

## Reproduce the accepted result

Run from the repository root. The accepted seed-406 CSV is a benchmark input. Git ignores the generated captures, frozen predictors, reports, and archives under `artifacts/phase-04/`. On a fresh checkout, restore that directory from the local benchmark evidence before running the offline scoring or refit commands. Choose a fresh report path.

```powershell
.\.venv\Scripts\python.exe -B harness/phase-04-helper/refine_timing.py score --csv data/workloads/phase-04-held-out-406.csv --capture artifacts/phase-04/held-out-406 --candidate artifacts/phase-04/frozen-406.json --report artifacts/phase-04/report-406-recheck.json
.\.venv\Scripts\python.exe -B -m unittest discover -s tests
.\.venv\Scripts\python.exe -B harness/phase-02-helper/verify_phase_02_workload.py
.\.venv\Scripts\python.exe -B harness/phase-03-helper/verify_phase_03.py
git diff --check
```

## Refit the predictor

The calibration archive contains the three raw SXM4 development series used for fitting, including the original seed-404 capture. Its entries use paths relative to the repository root. Extract it there before refitting.

```powershell
Expand-Archive -LiteralPath artifacts/phase-04/archive/calibration-inputs.zip -DestinationPath .
.\.venv\Scripts\python.exe -B harness/phase-04-helper/refine_timing.py fit --candidate artifacts/phase-04/frozen-406-refit.json
```

The early-experiments archive preserves the two original collector series, the PCIe capture, the exploratory scripts, and the earlier reports. It uses the same relative paths. [Calibration archive](../../artifacts/phase-04/archive/calibration-inputs.zip) · [Early experiments archive](../../artifacts/phase-04/archive/early-experiments.zip) · [Accepted report](../../artifacts/phase-04/report-406.json)
