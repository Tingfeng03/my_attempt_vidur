# Build log

This log records observed phase activity and verification evidence. Phase
scope and planned checks belong in the linked build plan; material decisions
and unresolved context belong in the linked phase context.

## Phase summary

| Phase | Status | Branch | Started | Completed | Evidence | Blockers |
|---|---|---|---|---|---|---|
| [00: Baseline verification](build/phase-00-baseline-verification.md) | Verification recorded; handoff pending | `main` (at initialization) | 2026-11-01 | — | [Context](context/phase-00-baseline-verification-context.md); verification entry below | Build plan status and handoff review remain outstanding. |
| [01: Multi-request inference and continuous batching](build/phase-01-multi-request-continuous-batching.md) | In progress | `feat/multi-request-and-continuous-batching` | 2026-11-01 | — | [Context](context/phase-01-multi-request-continuous-batching-context.md); acceptance entry below | Human handoff review and phase status reconciliation pending. |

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
