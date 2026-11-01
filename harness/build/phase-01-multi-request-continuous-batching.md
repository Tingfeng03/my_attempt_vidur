# Phase 01: Multi-request Inference and Continuous Batching

**Status:** Not started

## Source inputs

- User-approved phase 01 discussion: deterministic workloads, explicit continuous-batching semantics, resource-boundary tests, and comparison metrics; approval to record this plan is separate from implementation approval.
- `AGENTS.md`: human-led implementation, review, phase context, and evidence ownership.
- `harness/build/phase-00-baseline-verification.md`, `harness/context/phase-00-baseline-verification-context.md`, and `harness/build-log.md`: baseline scope, invariants, limitations, and observed verification.
- `README.md`, `requirements.txt`, `simulator/`, and `tests/`: current behavior, runtime requirements, implementation boundaries, and verification commands.

## Objective

Establish a deterministic, observable multi-request baseline for future scheduling comparisons. Extend and verify the existing batch-boundary scheduling behavior rather than replacing the simulator architecture.

## In-scope behavior

1. One batch executes at a time. Arrivals during execution wait until a subsequent batch boundary.
2. Process all arrivals and batch completion at a simulated timestamp before selecting a new batch. All same-time arrivals are eligible, and completed requests release cache before selection.
3. Consider eligible requests in original arrival order, using workload input order to break ties. Returning decode requests retain that ordering. This is an arrival-ordered selection policy that skips requests that do not fit; it does not guarantee strict FIFO service.
4. Select each request's full remaining prefill or one decode token, within the existing request-count, scheduled-token, and KV-cache limits. Reconsider skipped requests at later boundaries.
5. Preserve the convention that final prefill completion produces the first output token. Release cache when a request completes, and report a stall if unfinished work cannot progress.
6. Supply built-in deterministic multi-request scenarios and preserve the single-request regression scenario. Each run must use fresh request state.
7. Report first-token and completion timestamps, defined metrics, and batch membership/token counts sufficient to explain scheduling outcomes.

## Non-goals

Chunked prefill, prefix caching, preemption, eviction, alternative scheduling policies, multiple replicas, trace-file ingestion, stochastic workload generation, dependency changes, and hardware calibration are deferred. The phase does not establish that predictor estimates are accurate hardware measurements or that the baseline is starvation-free.

## Dependencies and prerequisites

Phase 00 is recorded as completed in its build file and its check outcomes are in the build log. Its context and log still contain stale pending-status statements; report that documentation inconsistency as a separate follow-up, preserving historical evidence. It does not define phase 01 behavior.

Use the existing Python 3.10+ environment and bundled profiling data. No new dependency or external system is planned. Before implementation, read the phase sources and agree on the first independently verifiable task.

## Expected files and components

- `simulator/simulator.py`, `event_queue.py`, and `replica_scheduler.py`: timestamp processing, eligibility ordering, batch selection, and lifecycle behavior.
- `simulator/request_generator.py`: deterministic scenarios with fresh request instances.
- `simulator/models.py`: first-token timestamp and any minimal ordering or result data needed.
- `simulator/__main__.py`: scenario selection and reporting.
- `tests/test_simulator.py`: deterministic timing, batch composition, cache lifecycle, ordering, and metric checks. Existing simultaneous-arrival expectations must reflect the approved new semantics.
- `README.md`: implemented scenario usage, policy, metric definitions, and limitations.

Prefer existing modules. New modules or tests should be introduced only when needed to keep responsibilities clear. The predictor, profiling data, and dependency manifest have no planned changes.

## Decisions and approval gate

The user approved the scope, scheduling rules, built-in scenarios, and this build-file path. Exact scenario names, CLI syntax, empty-workload reporting, and zero-duration throughput handling are unresolved implementation details; settle and document them before their tests are written. Do not invent passing evidence for them.

Obtain explicit approval to begin phase 01. The user remains the application-code implementer; the assistant provides explanations, pseudocode, review, and permitted verification. Writing a complete implementation or modifying application code requires an explicit request. Create `harness/context/phase-01-multi-request-continuous-batching-context.md` only when the phase begins, and record material decisions there. Follow build-log instructions when recording observed progress.

Credentials, external services, infrastructure changes, deployments, dependency installation, Git commits, and pushes require separate authorization if proposed. None is necessary to the planned work.

## Implementation and red/green/refactor plan

Complete these tasks in dependency order and review each before proceeding:

1. **Timestamp and scheduling contract.** Red: with a fixed-duration predictor, two requests arriving at time zero must both appear in the first batch. Current immediate scheduling is expected to fail this assertion; run it and record the actual result. Add checks for an arrival during execution and an arrival exactly at completion. Green: minimally defer selection until same-time events have been processed and preserve original arrival/input order across batches.
2. **Lifecycle and resource boundaries.** Red/check: assert that completed requests disappear from subsequent batches, released cache admits waiting work, and size/token/cache limits hold. Existing behavior may already pass some checks; record that rather than claiming a failing red. Green: make only the corrections needed to satisfy the approved contract. Retain explicit stall reporting.
3. **Deterministic scenarios.** Red: check that selected scenarios supply the prescribed arrivals and token lengths and that a second run receives unmodified request instances. Green: expose a small set of simultaneous, staggered, mixed-length, and completion/replacement workloads plus the original single-request case.
4. **Metrics and explanatory output.** Red: use a hand-calculated fixed-duration scenario to assert first-token timestamps and metric values, including a one-output-token request. Green: record timestamps at lifecycle transitions and compute the metrics below. Expose batch membership and scheduled token counts without unnecessary logging machinery.
5. **Regression and handoff.** Run the focused and broader commands, exercise the implemented scenario interface, review acceptance criteria, and record evidence and limitations. Obtain review before closing the phase.

Refactor only after focused checks pass, preserve approved behavior, and rerun affected checks. Avoid building a generic scheduling framework in this phase.

## Metric definitions

- Time to first token: `first_token_at - arrived_at`.
- Request latency: `completed_at - arrived_at`.
- Observation interval: last completion time minus first arrival time for a successfully completed workload, including idle gaps.
- Request throughput: completed request count divided by the observation interval.
- Output-token throughput: total generated output tokens divided by the same interval, including first tokens produced by prefill.

Define empty/zero-interval handling before implementation. A stalled workload must not be reported as a successful completed-workload comparison. Tests should establish metric correctness independently of learned timing predictions.

## Verification commands

Run from the repository root during the approved implementation phase:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_simulator.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_predictor.py
.\.venv\Scripts\python.exe -m unittest discover -s tests
.\.venv\Scripts\python.exe -m simulator
git diff --check
```

Scenario-specific CLI commands are unresolved until the interface is chosen. Record the actual commands used for each implemented scenario. The predictor test command checks regression only; fixed-duration doubles establish exact scheduling and metric expectations. No commands in this plan are evidence that a check has passed.

## Reliability, observability, and recovery

Maintain deterministic same-time ordering, monotonic simulation time, batch limits, correct token accounting, and cache release. Check cache growth at block boundaries. Keep batch observations sufficient to diagnose unexpected eligibility, token counts, and completion order.

Capacity can still prevent progress without preemption or eviction; test and document that limitation. Predictor extrapolation and omitted timing components remain limitations from the README. Built-in workloads need no credentials or personal data. No deployment or external recovery procedure is involved. On a failed invariant or stall, preserve diagnostic evidence and review the minimal correction; do not silently discard requests or broaden scope.

## Acceptance criteria

- Same-time arrivals share the first batch when limits permit; arrivals during a batch enter no earlier than its completion boundary.
- An arrival exactly at completion is eligible for the next selection, after cache release, independent of event insertion order.
- Original arrival/input order determines selection among eligible requests, including returning decodes; documented fit-based skipping is tested.
- Deterministic scenarios demonstrate continuing requests, newly admitted requests, and completed requests leaving, with correct output counts and no cache allocations remaining after successful completion.
- Batch-count, token-budget, cache-capacity, and cache-block-boundary checks pass; an impossible workload reports a stall.
- Scenario construction supplies fresh request state on repeated runs, and the original single-request case retains its token and completion conventions.
- Fixed-duration examples produce the expected first-token times, latencies, and throughputs, including one-output requests and defined empty/zero-interval handling.
- Scenario usage, metrics, baseline policy, and limitations are documented. Focused tests, the full suite, sample/scenario checks, and whitespace verification have recorded outcomes.
- Material decisions have provenance in phase context; observed evidence and limitations are recorded in the build log; significant review findings are resolved or explicitly accepted.

## Completion evidence and handoff

Record exact commands, observed failures and passes, environment versions, representative scenario outcomes, and any skipped checks with reasons. Link tests, material context, and review evidence rather than duplicating source or full output. Do not assert hardware accuracy or a scheduling advantage from this baseline alone.

Stop for human review when the acceptance criteria have evidence or when a blocker requires scope change. Hand off the baseline contract, remaining limitations, and implications for later scheduling comparisons. Do not begin phase 02 or any deferred technique without a separately approved plan.
