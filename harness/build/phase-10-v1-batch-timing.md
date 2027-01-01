# Phase 10 — V1 batch timing

**Approved 2027-01-01.** [Roadmap](../../PLANS.md#v1-fcfs-baseline) · [Phase 09 context](../context/phase-09-v1-prefix-preemption-and-scale-context.md) · [Build log](../build-log.md)

## Goal and scope

Estimate the duration of one vLLM V1 scheduling iteration from the work scheduled for that iteration. Test whether the predictor captures changes in duration when batch composition changes. This supports the FYP goal of comparing scheduling policies across workloads. Absolute duration also matters because timing changes which arrivals are eligible at the next dispatch.

Score recorded batches on the pinned FCFS engine and qualify one V1 timing candidate for Phase 11. Phase 11 owns independent dispatch and held-out end-to-end acceptance. Its existing TTFT, inter-token gap, end-to-end latency and throughput gates still apply. Policy implementation and claims about real-GPU policy rankings belong to later policy experiments.

Reuse the [Phase 09 reference environment](phase-09-v1-prefix-preemption-and-scale.md), including vLLM commit `42172ad18fbc22c89d0063184e4570cc84186e16`, pinned Llama 2 7B and tokenizer revisions, one verified Modal A100-SXM4-80GB, FP16, eager execution, 16-token KV blocks, chunked prefill and APC enabled. Use one active batch and disable speculation and asynchronous scheduling. Keep the legacy seed-406 predictor and score separate from V1 candidate selection.

## 10.1 — Verify timing measurements

Collect two measurements for every scored batch.

| Measurement | Boundary | Use |
|---|---|---|
| GPU model forward | CUDA events immediately around the model forward on its execution stream | Diagnose the operator estimate |
| Active engine step | Monotonic wall time from entry into the nonempty engine step after intake to its return with outputs | Score the duration that drives simulated batch completion |

Keep idle waits and time between steps outside the step target. Capture enqueue offsets separately. The engine step includes work outside the measured model forward, so report the difference as time outside the forward measurement. It can include sampling and synchronization as well as CPU work.

Adapt the [Phase 04 timing collector](../phase-03-helper/smoke_run.py#L341) and the [Phase 09 trace collector](../phase-09-helper/capture_v1.py). After warm-up, reset APC and verify starting cache state before each run. Buffer lightweight step timings. Reproduce each run's enqueue groups in a diagnostic pass for CUDA events and scheduler state. Synchronize CUDA after the diagnostic loop. Before joining timings to batch features, check step indices, ordered selections and scheduled counts, emissions and completions. Use a compact signature for the timing pass if needed. Reject a run if the two passes disagree. Record normal drains and completion counts, and keep batchless calls visible as a separate diagnostic.

Check capture overhead on representative warmed development cohorts using three alternating collector-on/off pairs with the same inputs and starting state. Compute the median of paired whole-workload wall-time ratios minus one. Require at most **2%** slowdown for the lightweight timing path. Keep GPU hooks and full snapshots in the separate diagnostic pass.

## 10.2 — Run controlled experiments and continuous workloads

Run both types of experiment from the outset. The saved Phase 09 unrelated and shared-system traces each contain just one pure-prefill step. Repeating a natural workload can reproduce the same few shapes. Use those traces for fixture design and collect fresh V1 timings for every score. [Phase 09 workloads](../phase-09-helper/development_fixtures.py)

| Dataset | Purpose |
|---|---|
| Development | Three warmed repetitions each of the existing unrelated and shared-system workloads. Include the controlled experiments below and a constrained-capacity recomputation fixture. |
| Reserved Phase 10 evaluation | Three warmed repetitions of a fresh long-prefix workload with different prompt/output lengths or arrival bursts, plus separate paired cases. Freeze the fixture definitions before fitting. Open the reserved timing results after candidate selection. |
| Phase 11 held-out | A separate fresh 1,000-request workload under the Phase 11 protocol. Keep its timings outside Phase 10. |

Record counts, distinct shapes and witness steps for uncached pure prefill, partially cached pure prefill, pure decode and mixed batches in both splits. In a pure-prefill batch, classify a step as partially cached if at least one request computes new prompt positions after confirmed APC reuse. Carry reuse history through continuing chunks. Prior context alone can come from the request's own earlier chunks. Tag chunk continuations, short chunks and recomputation separately.

| Required experiment | Vary | Hold fixed or verify |
|---|---|---|
| Uncached pure prefill | Newly scheduled prompt length | Zero prior context, same request count |
| Cached pure prefill | Reused prefix length | Same new chunk sizes, verify hits after priming |
| Decode concurrency | Number of decoding requests | Same context length per request |
| Decode context | Per-request context length | Same decode cohort size |
| Mixed batch | Prefill share of the token budget | Same total new tokens and matched context lengths within each operation type |
| Continuing chunk | Previously computed prompt length | Same new chunk size, verify earlier computation and zero APC hits |
| Recomputation after preemption | Amount of previously processed work repeated | Force release and resumption, compare prior high-water mark, restored context, repeated positions and preserved output history |

For each of the first six families, specify at least two distinct pairs in each split. Use different shapes for development and reserved evaluation. Measure each side at least three times with matched warm-up and starting conditions. Explicitly recreate intended cache contents after reset. Verify the realized batch against the declared controls. Repeat runs of one shape measure variability. Count only distinct shapes toward shape coverage.

Require a witnessed recomputation case in development. Score its feature correctness and report its timing separately. Repeated work can share the same computational shape as ordinary prefill, so a distinct timing trend is optional for this case. Include the feature tests in 10.4 in the fixture design before collecting data.

## 10.3 — Verify feature extraction and audit profiling coverage

Use the [existing operator model](../../simulator/predictor.py#L111) with its profiling CSVs, training settings and whole-batch sum of shared compute, prefill attention and decode attention. Keep the original legacy interface available. Fit no V1 correction for the first score. The Phase 04 seed-406 correction is a separate legacy benchmark.

Use the [V1 dispatch snapshot](../../simulator/models.py#L62). The scheduled counts are the tokens executed on this step, including recomputation. Prior context comes from `computed_before`, which includes APC tokens accepted before the scheduler advances progress for the new work. Use `output_before`, prompt length and prior computed position to distinguish ordinary decode from catch-up computation after preemption. A one-token prompt tail remains prefill work. A request that already emitted tokens can still need a chunk of recomputation. Use prior context with a consistent convention for the current query token and document it in the scorer. Preserve raw per-request context before the existing model aggregates or rounds it.

Verify the mapping with small CPU fixtures for uncached and cached prefills, a one-token prompt tail, ordinary decode, mixed work and resumption with preserved output history. Check the exact estimator inputs and a finite positive duration. Include a test where the same number of scheduled tokens attends to different prior contexts. Score the same recorded batches across candidates so timing alone cannot change the evaluation set.

Before calibration, derive ranges and observed feature combinations from the [compute](../../data/profiling/a100/llama2-7b/mlp.csv) and [attention](../../data/profiling/a100/llama2-7b/attention.csv) rows actually used to train each operator. Apply the same filters, missing-value handling and feature transformations as the predictor. Compare raw values with the exact inputs passed to each estimator.

| Operator | Audit |
|---|---|
| Shared compute | Total scheduled tokens and count rounded up to eight |
| Prefill attention | Individual chunk lengths, rounded square root of summed squared lengths, its square and the sum of individually rounded prior contexts |
| Decode attention | Decode request count, individual contexts and rounded integer mean context |
| Mixed steps | All applicable operator inputs and the split of scheduled work |

Classify each operator input as an exact training combination, an unseen combination inside all marginal ranges, or outside at least one range. Assign the most severe applicable category to each batch in that order and retain operator-level flags. Flag multi-request prefill and mixed execution separately because a matching aggregate input can represent a different workload from the profiled operation.

Include development cases around the 64-token minimum prefill size and 4,032-token maximum profiled context. In the saved Phase 09 long-prefix trace, 39 of 81 prefill-containing steps exceeded that context limit after aggregation. This refers to the sum across requests. Verify that the audit catches both ends of the range and distinguishes an unseen combination from a range violation. Repeat the audit on reserved data after selection.

## 10.4 — Score the baseline and test feature sufficiency

For GPU forward and active step, report batch counts, median signed relative error, median and p90 absolute relative error, measured duration ranges and duration-weighted bias. Relative error is `(predicted - measured) / measured`. Duration-weighted bias is the sum of signed duration errors divided by total measured duration. Report these by class and run, with diagnostics for chunk size, context, reuse and mixed-batch composition. Use the active-step errors as the quantitative acceptance check and GPU forward errors for attribution.

For each coverage category report observation count, fraction of observations, share of measured time, signed and absolute errors, and paired trends where available. Report controlled cases and continuous workloads separately. Identify the first out-of-range input per operator with the measured value, training bounds and step ID.

### Can different workloads produce identical predictions?

Run two additional controlled comparisons. Save the per-request inputs and assert equality of all baseline estimator inputs and predictions within each pair. Collect at least three observations per side in development and use distinct reserved variants. Compare both timing boundaries using the repeatability rule in 10.5.

- **Prefill context assignment.** Keep new chunk lengths at 512 and 64. Prime independent cached prefixes of 2,048 and 128 tokens, then swap which request receives the longer prefix. Verify actual reuse, the query lengths and the summed context of 2,176 in both batches. The proxy `sum(q_i * c_i + q_i * (q_i + 1) / 2)` counts causal query-key interactions for new work `q_i` and prior context `c_i`. The example gives 1,190,176 versus 330,016 interactions. Use measured durations to assess the effect on execution time.
- **Decode context distribution.** Compare two requests with contexts of 512 and 512 against two with 128 and 896. Hold batch size and mean context fixed while varying the maximum and spread.

A repeatable active-step difference that meets the informative-pair rule exposes information the baseline cannot distinguish. Review the missing feature before fitting. If the measured difference is below resolution, report the observed variation and retain the tested range as a limitation. A difference confined to GPU forward is diagnostic.

## 10.5 — Decide whether to retain, correct or reconsider

The following are **proposed Phase 10 thresholds** subject to development reference repeatability. Agree on the limits after the repeatability check and freeze them before tuning or opening reserved timings. They are engineering targets specific to the batch experiment.

| Check | Proposed target |
|---|---|
| Bias by batch class | Absolute value of median signed relative error at most 10% |
| Typical error by batch class | Median absolute relative error at most 15% |
| Tail error by batch class | P90 absolute relative error at most 30% |
| Accumulated active-step time | Absolute duration-weighted bias at most 10% per reserved workload repetition |
| Direction of paired changes | Correct sign for every informative reserved pair |
| Size of paired changes | Predicted percentage change within 10 percentage points of measured change for every informative reserved pair |

Apply the class gates to active-step errors in each split. Require at least 30 controlled observations per class per split. Score natural workloads separately by class across repetitions when there are at least 30 observations. Show smaller samples as descriptive evidence and report per-run counts and errors. Apply the accumulated-time gate to every full workload repetition. Include a scorer test with signed errors of −25%, −20%, −15%, 0%, 15%, 20% and 25%. Its signed median is zero and its median absolute error is 20%, so the typical-error gate must fail.

For each pair, calculate measured and predicted percentage changes from the respective median times relative to the declared baseline side. A pair is informative when the measured active-step repetition ranges do not overlap and the absolute change is at least 5%. Require at least one informative pair per split in each of the first six families in 10.2. The two equal-input comparisons in 10.4 may legitimately show no measurable difference. Apply both trend gates to every informative pair, including those comparisons. Report all inconclusive pairs. Insufficient required coverage or repeatability leaves the decision open.

1. **Retain** the baseline when it meets the development targets. Lock it for reserved scoring.
2. **Investigate structural errors before calibration.** Check whether misses cluster outside the profiling range or coincide with lost context information. A range flag alone warrants reporting. Repeatable failures associated with missing features, unsupported ranges or reversed trends require a feature or profiling review before proceeding. A global scale cannot distinguish identical inputs. Obtain a scope decision before changing the predictor architecture or collecting new operator profiles.
3. **Correct repeatable bias** only when the development evidence supports it. Try one additive overhead or multiplicative scale. Allow one small feature-based correction if a specific residual pattern remains. Fit on development data and compare candidates across distinct shapes or workloads. Use one parameter set across workloads. Prefer the simplest candidate meeting all development targets. If none qualifies, stop tuning and review the model.

## 10.6 — Evaluate on reserved runs, integrate and freeze

Lock the candidate, parameters, scorer and fixture definitions before viewing reserved timings. Compare the baseline and candidate on the same reserved batches. Require all agreed gates. A correction must also improve the metric that motivated it on comparable reserved evidence. Report both scores and any regression. If the candidate fails, review the cause. Any fit informed by these results requires fresh reserved evidence.

Wire the accepted V1 candidate into the CPU simulator through its existing batch-duration interface. Run a small integrated V1 workload with the real predictor and verify positive finite durations, non-overlapping steps, arrival handling, exact output targets, queue drain and restored free KV capacity. Keep fixed-duration replay for scheduling and KV parity. Run the unit suite, Phase 09 closeout regression matrix and legacy seed-406 rescore. Compare the seed-406 report to the accepted report excluding wall time.

Freeze the candidate with the profiling and workload digests, environment, effective engine settings, initial cache state, feature and measurement definitions, correction parameters if used, validation split, score report, and reproduction commands. Record coverage gaps and predictor limitations. Hand this package to Phase 11 once the capture, feature checks, timing gates, regressions and review pass.

## Planned commands and evidence

The following interfaces are proposed. Use fresh output paths and keep raw captures under `.venv/phase-10-modal/`. Each capture root contains separate run directories and a manifest that identifies its workload and timing/diagnostic files. Each dataset command includes controlled cases and full workloads. The development selection command records the baseline or the qualifying correction with its fit inputs and parameters. The CPU scorer should run independently of Modal, exit nonzero for invalid evidence or a missed acceptance gate, and report the failing check with a run, batch class or paired case. Baseline scoring during development still writes the diagnostic report when a proposed accuracy gate is missed.

```powershell
.\.venv\Scripts\python.exe -X utf8 -B -m modal run harness/phase-10-helper/capture_v1.py --dataset development --output-dir .venv/phase-10-modal/development
.\.venv\Scripts\python.exe -B harness/phase-10-helper/score_v1.py --capture .venv/phase-10-modal/development --candidate baseline --report .venv/phase-10-development-report.json
.\.venv\Scripts\python.exe -B harness/phase-10-helper/select_v1.py --capture .venv/phase-10-modal/development --output .venv/phase-10-candidate.json
.\.venv\Scripts\python.exe -X utf8 -B -m modal run harness/phase-10-helper/capture_v1.py --dataset reserved --output-dir .venv/phase-10-modal/reserved
.\.venv\Scripts\python.exe -B harness/phase-10-helper/score_v1.py --capture .venv/phase-10-modal/reserved --candidate .venv/phase-10-candidate.json --report .venv/phase-10-reserved-report.json
.\.venv\Scripts\python.exe -B -m unittest discover -s tests
.\.venv\Scripts\python.exe -B harness/phase-04-helper/refine_timing.py score --csv data/workloads/phase-04-held-out-406.csv --capture artifacts/phase-04/held-out-406 --candidate artifacts/phase-04/frozen-406.json --report .venv/phase-10-legacy-406.json
git diff --check
```

Begin with 10.1. Create `harness/context/phase-10-v1-batch-timing-context.md` when implementation begins and record material decisions there. The user leads application implementation. Keep observed commands and results in the build log at closeout, follow the phase learning review, and obtain separate approval for Phase 11.
