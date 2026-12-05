# Build log

This log records observed phase activity and verification evidence. Phase
scope and planned checks belong in the linked build plan; material decisions
and unresolved context belong in the linked phase context.

## Phase summary

| Phase | Status | Branch | Started | Completed | Evidence | Blockers |
|---|---|---|---|---|---|---|
| [00: Baseline verification](build/phase-00-baseline-verification.md) | Complete | `main` (at initialization) | 2026-11-01 | 2026-11-01 | [Context](context/phase-00-baseline-verification-context.md); verification and reconciliation entries below | None recorded. |
| [01: Multi-request inference and continuous batching](build/phase-01-multi-request-continuous-batching.md) | Complete | `feat/multi-request-and-continuous-batching` | 2026-11-01 | 2026-11-02 | [Context](context/phase-01-multi-request-continuous-batching-context.md); acceptance and reconciliation entries below | None recorded. |
| [02: Baseline scheduling policies and workload evaluation](build/phase-02-baseline-scheduling-and-workloads.md) | In progress | `feat/baseline-scheduling-and-workload-evaluation` | 2026-11-02 | — | [Context](context/phase-02-baseline-scheduling-and-workloads-context.md); phase start entry below | None recorded. |

## Activity

## 2026-11-01 — Phase 00: Baseline verification

- **Authorization:** The user requested verification of phase 00, then requested that the confirmed findings be recorded. No behavior changes were authorized or made.
- **Focused checks:** `.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_predictor.py` passed 4 tests; `.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_simulator.py` passed 8 tests.
- **Broader checks:** `.\.venv\Scripts\python.exe -m unittest discover -s tests` passed 12 tests. `.\.venv\Scripts\python.exe -m simulator` exited successfully, reporting one completed request, completion time 0.018864000 seconds, and zero remaining KV-cache allocations. The reporting matches the description in [README](../README.md).
- **Environment:** Python 3.12.6, NumPy 2.5.4, pandas 3.1.0, and scikit-learn 1.9.1, observed from the local virtual environment.
- **Limitations:** The sample time is an estimate, not a hardware measurement; the checks do not establish hardware predictive accuracy. No new failing test or behavior change was specified. No discrepancy in the sample's documented reporting was observed.
- **Handoff:** The user stated phase 00 was done. The build plan still says `Not started`; phase status reconciliation and handoff review remain outstanding. This entry supersedes the initialization entry's pending-verification statements; it does not change that historical entry.
- **References:** [Build plan](build/phase-00-baseline-verification.md), [phase context](context/phase-00-baseline-verification-context.md), and [README](../README.md).

## 2026-11-01 13:23 MYT (UTC+08:00) — Phase 00: Initialize build log

- **Status:** `Not started` → `Not started`.
- **Branch:** `main`, observed with `git branch --show-current`.
- **Authorized scope:** The user requested this build log. The separate
  baseline verification scope and approval gate are in the
  [phase build plan](build/phase-00-baseline-verification.md).
- **Changes:** Initialized `harness/build-log.md`. The phase context already
  existed before this logging task.
- **Red:** Not applicable; no behavior change or failing test is specified for
  this logging task.
- **Green:** Not run. The phase's focused checks have not been attempted as
  phase 00 verification.
- **Refactor:** None; this task only initializes the log.
- **Verification:** Pre-write `git diff --check` produced no errors; Git does not
  include untracked files in that check. No phase 00 test or sample command was
  run for this entry.
- **Review:** No phase review or sign-off is recorded.
- **Operational evidence:** No deployment, external service, or recovery action
  was involved in this logging task.
- **Limitations:** Baseline outcomes, dependency versions for the baseline run,
  and hardware accuracy remain unverified for phase 00. Earlier integration
  evidence in conversation and the README is not a phase 00 verification run.
- **Blockers:** The build plan requires explicit approval before the phase begins.
- **Next action:** Obtain phase-start authorization before running the planned
  baseline checks; this log entry does not authorize those checks.
- **Evidence references:** [Build plan](build/phase-00-baseline-verification.md),
  [phase context](context/phase-00-baseline-verification-context.md), and
  [README](../README.md).

## 2026-11-02 02:57 MYT (UTC+08:00) — Phase 01: Implementation and acceptance verification

- **Status:** `Not started` → `In progress`. The user approved phase 01, participated in implementation, and requested completion of the remaining work and an acceptance check. The phase build file still says `Not started`; it has not been reconciled in this logging task.
- **Branch:** `feat/multi-request-and-continuous-batching`, observed with `git branch --show-current`.
- **Authorized scope:** [Phase 01 build plan](build/phase-01-multi-request-continuous-batching.md), including workload selection, metrics, batch reporting, and scheduling verification.
- **Changes:** Added CLI scenario selection and reporting, exercised both arrival/completion tie orders, updated usage documentation and phase context, and verified the previously implemented scheduling, workload, and metrics behavior.
- **Red:** `.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_cli.py` initially failed because `--scenario staggered` was unrecognized. Earlier observed simulator tests failed on an empty event-queue peek and later on request constructor ordering; those implementation errors were corrected before this acceptance check.
- **Green:** `.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_cli.py` passed 2 tests; `.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_simulator.py` passed 17 tests, including both event tie orders and resource boundaries. The CLI red check passed after implementation.
- **Refactor:** No broad refactor; replaced the CLI batch-time separator with ASCII after its earlier Windows output displayed a replacement character. Final scenario runs below confirmed readable output.
- **Verification:** `.\.venv\Scripts\python.exe -m unittest discover -s tests` passed 35 tests; focused predictor and metrics commands using `-p test_predictor.py` and `-p test_metrics.py` passed 4 and 8 tests respectively. The earlier focused generator command using `-p test_request_generator.py` passed 4 tests. `.\.venv\Scripts\python.exe -m simulator`, and the same command with `--scenario simultaneous` and `--scenario staggered`, all exited successfully with 1, 2, and 3 completed requests respectively and zero remaining cache allocations. The CLI unit test confirms an invalid scenario is rejected before predictor training. `git diff --check` passed; it does not inspect untracked files.
- **Review:** Acceptance criteria were checked against tests, scenario outputs, documentation, and context. Human handoff review and formal sign-off are not yet recorded.
- **Operational evidence:** No deployment, external service, credentials, or recovery procedure was involved. Stall reporting and rejection of invalid durations are covered by simulator tests; no production recovery procedure was exercised.
- **Limitations:** Timings are model estimates, not hardware validation; fixed-duration tests establish the mixed-batch expectations. The real-predictor staggered run did not overlap arrivals. Cache preemption/eviction and measured large-workload batch-record memory cost remain outside this phase.
- **Blockers:** No implementation or test blocker observed; formal handoff review and status reconciliation remain pending. The separate phase 00 log/plan status discrepancy remains unresolved.
- **Next action:** Present the phase 01 acceptance results for human review. Do not start phase 02 implicitly.
- **Evidence references:** [Phase plan](build/phase-01-multi-request-continuous-batching.md), [phase context](context/phase-01-multi-request-continuous-batching-context.md), [simulator tests](../tests/test_simulator.py), [metrics tests](../tests/test_metrics.py), [CLI tests](../tests/test_cli.py), and [README](../README.md). Environment: Python 3.12.6, NumPy 2.5.4, pandas 3.1.0, scikit-learn 1.9.1.

## 2026-11-02 10:01 MYT (UTC+08:00) — Phase 00: Status reconciliation

- **Status:** `Verification recorded; handoff pending` → `Complete`. This corrects the phase summary and supersedes the status-pending statements in the 2026-11-01 baseline verification entry.
- **Branch:** `feat/multi-request-and-continuous-batching`, observed with `git branch --show-current`; phase 00 verification was previously recorded on `main`.
- **Authorized scope:** The user requested document reconciliation; phase 00 scope remains in its [build plan](build/phase-00-baseline-verification.md).
- **Changes:** Updated the current summary and corrected stale phase context in a separate documentation step; no application behavior changed.
- **Red:** Not applicable; this is status reconciliation of a baseline-only phase.
- **Green:** Not rerun for phase 00 separately; the 2026-11-01 entry records the focused predictor and simulator checks and their results.
- **Refactor:** None; no application code changed in this reconciliation.
- **Verification:** Reviewed the existing phase 00 evidence and plan. The current repository full suite, `.\.venv\Scripts\python.exe -m unittest discover -s tests`, passed 35 tests; this later run does not replace the historical phase 00 evidence.
- **Review:** The user previously marked phase 00 complete after receiving the baseline verification and proceeded to phase 01; the plan records `Completed`. No separate review artifact was found.
- **Operational evidence:** No deployment, external service, or recovery procedure was involved.
- **Limitations:** Predictor timings remain simulated estimates, not hardware validation. The original phase 00 checks and their limitations remain in the historical entry.
- **Blockers:** None recorded for phase 00.
- **Next action:** No phase 00 work is authorized by this correction.
- **Evidence references:** [Phase 00 plan](build/phase-00-baseline-verification.md), [phase 00 context](context/phase-00-baseline-verification-context.md), and the 2026-11-01 verification entry above.

## 2026-11-02 10:01 MYT (UTC+08:00) — Phase 01: Handoff acceptance and status reconciliation

- **Status:** `In progress` → `Complete`. This supersedes the pending-review and plan-status statements in the 2026-11-02 02:57 acceptance entry; the user subsequently marked the plan completed in commit `1d05436`.
- **Branch:** `feat/multi-request-and-continuous-batching`, observed with `git branch --show-current`.
- **Authorized scope:** The user requested reconciliation and confirmed review and acceptance of the phase 01 results and documented limitations.
- **Changes:** Updated the current summary; corrected stale statements in the plan and contexts in a separate documentation step. No application or test code changed in this reconciliation.
- **Red:** Not applicable to this documentation correction. The earlier acceptance entry preserves the observed CLI red check and prior failures.
- **Green:** Focused checks were not rerun for this correction; their observed results remain in the 2026-11-02 02:57 entry.
- **Refactor:** None; no application code changed.
- **Verification:** Reviewed the phase plan, context, build log, current repository status, and commit history. `.\.venv\Scripts\python.exe -m unittest discover -s tests` passed all 35 tests. Earlier acceptance evidence records the focused tests, three predictor-backed scenarios, and whitespace check.
- **Review:** The user explicitly confirmed having reviewed and accepted the phase 01 results and documented limitations during this reconciliation. No separate code-review artifact was found.
- **Operational evidence:** No deployment, external service, credentials, or recovery procedure was involved in this reconciliation.
- **Limitations:** Predictor estimates are not hardware measurements; preemption and eviction are excluded; large-workload batch-record memory cost is unmeasured. See [phase context](context/phase-01-multi-request-continuous-batching-context.md) and the acceptance entry.
- **Blockers:** None recorded for phase 01. Phase 02 scope and authorization are not established by this sign-off.
- **Next action:** Await the user's direction for the next milestone.
- **Evidence references:** [Phase 01 plan](build/phase-01-multi-request-continuous-batching.md), [phase 01 context](context/phase-01-multi-request-continuous-batching-context.md), commit `1d05436`, and the 2026-11-02 02:57 acceptance entry above.

## 2026-11-02 13:11 MYT (UTC+08:00) — Phase 02: Authorization and guided start

- **Status:** `Not started` → `In progress`. The user approved the phase plan and authorized beginning implementation.
- **Branch:** `feat/baseline-scheduling-and-workload-evaluation`, observed with `git branch --show-current`.
- **Authorized scope:** The [phase plan](build/phase-02-baseline-scheduling-and-workloads.md) covers four scheduling policies, expanded workloads, TBT, and comparative evaluation; application implementation remains human-led.
- **Changes:** The plan status and [phase context](context/phase-02-baseline-scheduling-and-workloads-context.md) were updated in a separate step before this log entry. No application code or tests were changed.
- **Red:** Not yet run. No new policy test has been written for phase 02.
- **Green:** Not yet applicable to a new policy. The existing focused simulator test command below passed as a starting baseline.
- **Refactor:** None; implementation has not begun.
- **Verification:** `.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_simulator.py` passed 17 tests. These existing tests do not establish phase 02 policy behavior.
- **Review:** No phase 02 implementation or review finding exists yet.
- **Operational evidence:** No deployment or external service was involved.
- **Limitations:** New policies, workloads, TBT, and evaluation have not been implemented or verified. Predictor timings remain estimates as described in the phase 01 context.
- **Blockers:** None recorded.
- **Next action:** Guide the user through a focused arrival-ordered versus FCFS test and the minimal policy-selection implementation.
- **Evidence references:** [Phase plan](build/phase-02-baseline-scheduling-and-workloads.md), [phase context](context/phase-02-baseline-scheduling-and-workloads-context.md), and [simulator tests](../tests/test_simulator.py).
