# Build log

This log records observed phase activity and verification evidence. Phase
scope and planned checks belong in the linked build plan; material decisions
and unresolved context belong in the linked phase context.

## Phase summary

| Phase | Status | Branch | Started | Completed | Evidence | Blockers |
|---|---|---|---|---|---|---|
| [00: Baseline verification](build/phase-00-baseline-verification.md) | Complete | `main` (at initialization) | 2026-11-01 | 2026-11-01 | [Context](context/phase-00-baseline-verification-context.md); verification and reconciliation entries below | None recorded. |
| [01: Multi-request inference and continuous batching](build/phase-01-multi-request-continuous-batching.md) | Complete | `feat/multi-request-and-continuous-batching` | 2026-11-01 | 2026-11-02 | [Context](context/phase-01-multi-request-continuous-batching-context.md); acceptance and reconciliation entries below | None recorded. |
| [02: Run a 1,000-request workload locally](build/phase-02-baseline-scheduling-and-workloads.md) | Complete | `feat/baseline-scheduling-and-workload-evaluation` | 2026-11-02 | 2026-12-05 | [Context](context/phase-02-baseline-scheduling-and-workloads-context.md) and closeout entry below | None recorded. |
| [03: Match vLLM scheduling and KV-cache behavior](build/phase-03-vllm-scheduling-and-kv-cache.md) | Complete | `feat/baseline-scheduling-and-workload-evaluation` | 2026-12-05 | 2026-12-06 | [Context](context/phase-03-vllm-scheduling-and-kv-cache-context.md) and closeout evidence below | None observed. |
| [04: Held-out scheduling and timing validation](build/phase-04-held-out-timing-validation.md) | Complete | `feat/baseline-scheduling-and-workload-evaluation` | 2026-12-06 | 2026-12-07 | [Context](context/phase-04-held-out-timing-validation-context.md) and [accepted seed-406 report](../artifacts/phase-04/report-406.json) | None observed. |
| [05: Capture a pinned V1 FCFS reference](build/phase-05-v1-fcfs-reference.md) | Complete | `feat/v1-baseline` | 2026-12-07 | 2026-12-17 | [Manifest](../.venv/phase-05-modal/fcfs-smoke/manifest.json), [decision trace](../.venv/phase-05-modal/fcfs-smoke/decisions.jsonl), and closeout entry below | None observed. |
| [06: Replay V1 FCFS scheduling on CPU](build/phase-06-v1-fcfs-replay.md) | Complete | `feat/v1-baseline` | 2026-12-17 | 2026-12-19 | [Verification harness](phase-06-helper/verify_v1.py) and closeout entry below | None within Phase 06. |
| [07: V1 physical KV-cache management and preemption](build/phase-07-v1-kv-cache-and-preemption.md) | Complete | `feat/v1-baseline` | 2026-12-20 | 2026-12-20 | [Replay harness](phase-06-helper/verify_v1.py) and technical closeout below | None within Phase 07. |
| [08: V1 automatic prefix caching](build/phase-08-v1-automatic-prefix-caching.md) | Complete | `feat/v1-baseline` | 2026-12-21 | 2026-12-30 | [Paired replay](phase-08-helper/replay_v1.py) and technical closeout below | None within Phase 08. |
| [09: V1 prefix caching under preemption and at scale](build/phase-09-v1-prefix-preemption-and-scale.md) | Complete | `feat/v1-baseline` | 2026-12-31 | 2027-01-01 | [Capacity selection](../.venv/phase-09-modal/prefix-stress/selection.json) and technical closeout below | None within Phase 09. |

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

## 2026-12-05 22:23 MYT (UTC+08:00) — Phase 02: Standalone verification and closeout

- **Status:** `In progress` → `Complete`.
- **Branch:** `feat/baseline-scheduling-and-workload-evaluation`, observed with `git branch --show-current`.
- **Authorized scope:** The user approved a standalone 1,000-request run and requested closeout after reporting a successful run of the verification command. This supersedes the four-policy scope in the 2026-11-02 start entry. [Revised Phase 02 build](build/phase-02-baseline-scheduling-and-workloads.md)
- **Changes:** Added the deterministic fixture and its generator, CSV loader, and verification runner during the phase. At closeout, repaired the generator's repository-root path after the helper moved into `harness/phase-02-helper/`. The roadmap, build, and context now describe the accepted harness entry point.
- **Red:** During fixture development, `.\.venv\Scripts\python.exe -B -m unittest discover -s tests` reported three failures and four errors when a draft loop appended the workload to the built-in scenarios. Duplicate request IDs caused the simulator errors. The user removed that loop before closeout. The moved-generator path issue was identified by inspecting its parent-directory expression.
- **Green:** `.\.venv\Scripts\python.exe -B harness/phase-02-helper/generate_phase_02_workload.py` regenerated the root CSV byte for byte, verified with SHA-256 using PowerShell `Get-FileHash`. `.\.venv\Scripts\python.exe -B harness/phase-02-helper/verify_phase_02_workload.py` completed all 1,000 requests exactly once with 20,000 output tokens and the expected output count for each request. All 899 batches respected both limits. Eight of the first 20 eligible requests queued. KV occupancy peaked at 1,211 of 4,096 blocks, then returned to zero when the queues drained.
- **Refactor:** The helpers isolate fixture generation and verification from simulator application code.
- **Verification:** `.\.venv\Scripts\python.exe -B -m unittest discover -s tests` passed all 35 tests. `.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p test_simulator.py -k exhausted_cache` passed the deliberate cache-stall case. `.\.venv\Scripts\python.exe -B -m simulator`, the same command with `--scenario simultaneous`, and the same command with `--scenario staggered` each exited successfully and released all cache allocations. A Python stdin probe through `.\.venv\Scripts\python.exe -B -` checked the CSV arrival boundary, file order, fresh requests, a bad header, a nonnumeric ID, an incomplete row, and a row with an extra column. The scale run measured 40.172 simulated seconds, 497.85 output tokens per simulated second, and 36.65 seconds of local verification wall time.
- **Review:** The user reported running the verification successfully and authorized the closeout. Reviewed the harness results against the revised acceptance criteria and resolved the generator path finding.
- **Operational evidence:** The fixture regenerated to repository `data/workloads/` with identical SHA-256 `C40A3FE0E23FD194C2E1BED48715885816962FD3C7444C2D542ECE79692A99AE`. The run used the bundled Llama 2 7B A100 profiles and a local quota of 4,096 blocks of 16 tokens.
- **Limitations:** The workload is synthetic and peak occupancy stayed below the configured quota. vLLM parity, cache preemption under pressure, and hardware timing accuracy are planned for later phases.
- **Blockers:** None.
- **Next action:** Obtain user approval to begin Phase 03 and capture the vLLM reference workload.
- **Evidence references:** [Phase 02 build](build/phase-02-baseline-scheduling-and-workloads.md), [phase context](context/phase-02-baseline-scheduling-and-workloads-context.md), [fixture](../data/workloads/phase-02-development.csv), and [verification runner](phase-02-helper/verify_phase_02_workload.py).

## 2026-12-05 23:39 MYT (UTC+08:00) — Phase 03: Authorization and local preflight

- **Status:** `Not started` → `In progress`.
- **Branch:** `feat/baseline-scheduling-and-workload-evaluation`, observed with `git status --short --branch`.
- **Authorized scope:** The user approved starting with the Modal reference after reviewing the capture and startup requirements. [Phase 03 build](build/phase-03-vllm-scheduling-and-kv-cache.md)
- **Changes:** Recorded the approved build and phase context in a separate documentation step. Installed Modal `1.7.0` in an isolated local environment under `.venv/phase-03-modal/`.
- **Red:** No Phase 03 behavior or acceptance test exists yet. The first local PyPI access attempt failed to reach the sandbox proxy. The installation succeeded with network approval.
- **Green:** `.\.venv\phase-03-modal\Scripts\python.exe -B -m modal --version` reported `1.7.0`. A local Python preflight constructed `modal.Image.from_registry()` with the digest in the phase build and applied `.entrypoint([])` successfully.
- **Refactor:** No refactor was needed for documentation and local preflight.
- **Verification:** `.\.venv\Scripts\python.exe -B -m unittest discover -s tests` passed all 35 tests. `.\.venv\Scripts\python.exe -B harness/phase-02-helper/verify_phase_02_workload.py` completed 1,000 requests exactly once, generated 20,000 output tokens, checked all 899 batches, and reported zero remaining KV blocks.
- **Review:** Reviewed ordered victim capture, both cache boundaries, scheduler-call arrival eligibility, and the Modal entrypoint against pinned source and incorporated the details in the approved build.
- **Operational evidence:** Verified the `linux/amd64` manifest digest on the [official Docker Hub image page](https://hub.docker.com/layers/vllm/vllm-openai/v0.6.4.post1/images/sha256-55a88146a4da0b6e193431b5b1d3492dfd7bebdc16919df4d031273e85a6157c). The local image construction check did not pull or boot the image. No GPU job or deployment was started.
- **Limitations:** Reference capture, the eviction hook at runtime, and simulator parity have yet to be verified.
- **Blockers:** Modal account sign-in and approved access to the gated weights through a workspace secret are required for the smoke run.
- **Next action:** Implement the two-request capture smoke test and run it after the workspace and model access are available.
- **Evidence references:** [Phase 03 build](build/phase-03-vllm-scheduling-and-kv-cache.md), [phase context](context/phase-03-vllm-scheduling-and-kv-cache-context.md), and [Phase 02 verification runner](phase-02-helper/verify_phase_02_workload.py).

## 2026-12-06 11:14 MYT (UTC+08:00) — Phase 03: Synthetic GPU preflight

- **Status:** `In progress` → `In progress`.
- **Branch:** `feat/baseline-scheduling-and-workload-evaluation`, observed with `git status --short --branch`.
- **Authorized scope:** The user asked to advance Phase 03 while gated weight access is pending. The preflight exercised the reference instrumentation with dummy weights. [Phase 03 build](build/phase-03-vllm-scheduling-and-kv-cache.md)
- **Changes:** Added the interpreter compatibility step to the phase build and recorded the startup dependency in the phase context. The probe ran as an ephemeral Modal app supplied over standard input.
- **Red:** The first `modal run -` (below), with the inherited entrypoint cleared, built the pinned image but exited 1. Modal could not determine the image's Python version. [Failed run](https://modal.com/apps/brendansong04/main/ap-9QCsPiqR7eIpdkps57ibsy)
- **Green:** The retry added `ln -sf "$(command -v python3)" /usr/bin/python` to the image build. Modal started the function, which reported Python 3.12.7 at build time, vLLM `0.6.4.post1`, FlashAttention, and an NVIDIA A100 80GB PCIe at runtime. [Passing run](https://modal.com/apps/brendansong04/main/ap-yeu5vHsVTnStA7kvqa56u0)
- **Refactor:** No refactor was needed. The probe used a temporary model config and runtime wrappers around the scheduler calls.
- **Verification:** Piped the probe into `.\.venv\phase-03-modal\Scripts\python.exe -X utf8 -B -m modal run -`. The retry exited 0. Both smoke requests emitted their requested output lengths. The final decode held two blocks immediately after scheduling and zero after completion. With 256 forced blocks, request `6` lost its allocation on the third scheduler call and resumed on the ninth with 225 scheduled tokens. All six requests emitted eight tokens each, and both cases recovered all 256 free blocks.
- **Review:** Confirmed that the capture hooks expose the victim ID and both cache boundaries. Multi-victim ordering and exact CPU replay parity remain to be verified.
- **Operational evidence:** The app stopped after the ephemeral run completed. The retry reused the image's bundled interpreter. NCCL reported an implicit process-group teardown at exit.
- **Limitations:** The probe used a one-layer Llama configuration, random weights, raw token IDs, and a block override. No reference cache capacity or timing measurement was taken. The development CSV, loaded tokenizer, and Llama 2 weights were outside this check.
- **Blockers:** Approved access to `meta-llama/Llama-2-7b-hf` through a Modal Secret is still required for the reference.
- **Next action:** Carry the validated hooks and image fix into the two-request reference capture.
- **Evidence references:** [Phase 03 build](build/phase-03-vllm-scheduling-and-kv-cache.md), [phase context](context/phase-03-vllm-scheduling-and-kv-cache-context.md), and the Modal run links above.

## 2026-12-06 12:08 MYT (UTC+08:00) — Phase 03: Pinned Llama 2 smoke

- **Status:** `In progress` → `In progress`.
- **Branch:** `feat/baseline-scheduling-and-workload-evaluation`.
- **Authorized scope:** The user confirmed access to the gated model and created the workspace secret for the two-request smoke. [Phase 03 build](build/phase-03-vllm-scheduling-and-kv-cache.md)
- **Changes:** Ran the standalone smoke script in reference mode and saved its manifest and two decision records. Updated the phase context with the resolved access dependency.
- **Red:** Not applicable to this run; no code change was needed for the reference smoke.
- **Green:** Modal loaded the pinned model and tokenizer and exited 0. [Modal run](https://modal.com/apps/brendansong04/main/ap-aIXG8H0Fc3KgDah4MOfAOb)
- **Refactor:** None.
- **Verification:** `.\.venv\phase-03-modal\Scripts\python.exe -X utf8 -B -m modal run harness/phase-03-helper/smoke_run.py --reference --output-dir .venv/phase-03-modal/smoke-reference-20261206` succeeded. A Python stdin check through `.\.venv\Scripts\python.exe -B -` verified the manifest checksum, arrivals, batch decisions, completion counts, and cache snapshots. The final decode held two blocks before execution and zero after completion. Both requests produced their requested output lengths, and the cache recovered all 7,414 blocks.
- **Review:** Verified the trace against the two-request smoke expectations. Full development and pressure captures and simulator parity are pending.
- **Operational evidence:** vLLM `0.6.4.post1` ran with FP16 and FlashAttention on an A100-SXM4-80GB. The app stopped after the run. NCCL warned about implicit process-group teardown at exit.
- **Limitations:** Capacity is an observation for this launch. This run did not exercise reference preemption or score timing accuracy.
- **Blockers:** None for reference access.
- **Next action:** Prepare the shared CSV capture for the development and constrained-capacity reference runs.
- **Evidence references:** The saved `manifest.json` and `decisions.jsonl` are in `.venv/phase-03-modal/smoke-reference-20261206/`. See the linked Modal run, [phase build](build/phase-03-vllm-scheduling-and-kv-cache.md), and [phase context](context/phase-03-vllm-scheduling-and-kv-cache-context.md).

## 2026-12-06 12:16 MYT (UTC+08:00) — Phase 03: Development and pressure reference captures

- **Status:** `In progress` → `In progress`.
- **Branch:** `feat/baseline-scheduling-and-workload-evaluation`.
- **Authorized scope:** The user approved proceeding with the 1,000-request development capture and the constrained-cache reference capture. [Phase 03 build](build/phase-03-vllm-scheduling-and-kv-cache.md)
- **Changes:** Extended `harness/phase-03-helper/smoke_run.py` to pace CSV arrivals, preserve file order for ties, and record the source CSV hash. Added the six-request [pressure workload](../data/workloads/phase-03-kv-pressure.csv).
- **Red:** The first offline development check required growth and release on the same scheduler call. The trace contains both on separate calls. Corrected the check to match the development criterion. The earlier two-request smoke covers same-step growth and release.
- **Green:** Both jobs exited 0. The development workload completed 1,000 requests and 20,000 output tokens in 1,222 decisions. It peaked at 1,007 of 7,414 blocks and recovered all 7,414. The pressure workload completed six requests and 48 output tokens in 14 decisions and recovered all 256 blocks.
- **Refactor:** Reused the two-request capture hooks for both paced CSV runs. Compressed the JSONL for transport and retained plain JSONL locally.
- **Verification:** Ran the commands below from the repository root. `.\.venv\Scripts\python.exe -B -m unittest discover -s tests` passed all 35 tests. An offline check through `.\.venv\Scripts\python.exe -B -` verified both CSV hashes, arrival order and offsets, output counts, both resource snapshots on every step, and final drain.
- **Review:** The development trace contains waiting prefills competing with live decodes, binding token limits, cache growth, and releases. In the pressure trace, request `6` was preempted on call 3 and resumed on call 9 with 225 scheduled tokens. All six requests completed with eight output tokens each.
- **Operational evidence:** Both runs used the pinned model and tokenizer revision, vLLM `0.6.4.post1`, FlashAttention, and an A100-SXM4-80GB. The ephemeral apps stopped after completion.
- **Limitations:** The traces record engine-step timing. Simulator parity, predictor timing accuracy, and the independent predictor-driven development run remain open.
- **Blockers:** None observed.
- **Next action:** Implement and verify the local scheduler policy and arrival-driven replay against the captured decisions.
- **Evidence references:** [Development Modal run](https://modal.com/apps/brendansong04/main/ap-wdWC8L72pcWaJMLM9NZMnU) and [pressure Modal run](https://modal.com/apps/brendansong04/main/ap-Ku4tXpHgfD2Rr64Obspi21). Each output directory below contains its manifest and decision trace.

```powershell
.\.venv\phase-03-modal\Scripts\python.exe -X utf8 -B -m modal run harness/phase-03-helper/smoke_run.py --reference --workload-csv data/workloads/phase-02-development.csv --output-dir .venv/phase-03-modal/reference-development-20261206
.\.venv\phase-03-modal\Scripts\python.exe -X utf8 -B -m modal run harness/phase-03-helper/smoke_run.py --reference --workload-csv data/workloads/phase-03-kv-pressure.csv --block-override 256 --output-dir .venv/phase-03-modal/reference-pressure-20261206
```

## 2026-12-06 12:29 MYT (UTC+08:00) — Phase 03: Local baseline comparison

- **Status:** `In progress` → `In progress`.
- **Branch:** `feat/baseline-scheduling-and-workload-evaluation`.
- **Authorized scope:** Run the established local simulator against the development workload and check its decisions against the captured references.
- **Changes:** Recorded the CPU run and the first decision divergence for each captured workload.
- **Red:** The development trace diverged at call 1 with the same 20 eligible arrivals. vLLM selected IDs 1–10 (3,712 tokens) and stopped at request `11`, which needed 512 tokens with 384 remaining. The baseline skipped ahead to IDs `13` and `14`, using all 4,096 tokens. The pressure trace matched through two calls. On call 3 vLLM preempted `6` and selected IDs 1–5, while the baseline retained `6` and selected IDs `1` and `2`.
- **Green:** The independent predictor-driven baseline run completed all 1,000 development requests exactly once, produced the expected 20,000 output tokens, and recovered all 7,414 free blocks. It recorded 899 batches, peak occupancy of 1,211 blocks, 40.172 simulated seconds, and 50.42 seconds of local wall time.
- **Refactor:** None. This comparison used the existing scheduler and simulator entry points.
- **Verification:** Used `.\.venv\Scripts\python.exe -B -` for two stdin probes. The predictor-driven probe used the development CSV's declared offsets, the bundled predictor, and the capacity from the development manifest. It checked per-request output lengths, both batch limits, and queue and cache drain. The replay probe injected each captured arrival delta using a fixed-duration predictor, compared ordered scheduled IDs and token counts, blocks and completions, and stopped at the first mismatch per trace.
- **Review:** The observed differences isolate queue admission and decode preemption from predictor timing. The existing baseline remains a regression case.
- **Operational evidence:** Both probes ran locally using the saved captures.
- **Limitations:** The first-divergence probe does not establish later decision parity. Acceptance of the opt-in scheduler and its predictor-driven run remains open.
- **Blockers:** None observed.
- **Next action:** Use the first development mismatch as the focused acceptance example for the opt-in scheduler's waiting-queue admission.
- **Evidence references:** [Baseline scheduler](../simulator/replica_scheduler.py), [phase build](build/phase-03-vllm-scheduling-and-kv-cache.md), and the two reference capture directories in the preceding entry.

## 2026-12-06 12:40 MYT (UTC+08:00) — Phase 03: Opt-in prefill and decode policy

- **Status:** `In progress` → `In progress`.
- **Branch:** `feat/baseline-scheduling-and-workload-evaluation`.
- **Authorized scope:** Add the opt-in scheduler for waiting-queue admission and ordinary decode handling.
- **Changes:** Added `VLLMReplicaScheduler` through the existing `select_batch()` interface. It admits full prefills in queue order, stops at the first blocked prefill, and accounts for the live-sequence limit and cache watermark. A step admitting prefills defers decodes. Added focused scheduler and event-loop tests. The CLI and Phase 02 runner continue to select the original policy.
- **Red:** The previous local baseline comparison records the development mismatch on call 1 and the pressure mismatch on call 3.
- **Green:** With the opt-in policy, the first development decision selected IDs 1–10 and scheduled 3,712 tokens. The replay matched all 1,222 development decisions. The pressure replay matched its first two calls and still diverged at the eviction on call 3.
- **Refactor:** Kept the existing simulator constructor and batch interface for this increment.
- **Verification:** `.\.venv\Scripts\python.exe -B -m unittest discover -s tests` passed all 40 tests and `git diff --check` passed. Two probes through `.\.venv\Scripts\python.exe -B -` checked the captured arrival deltas, ordered selections, block counts, and completions, and independently ran the development CSV on the bundled predictor. The independent run completed all 1,000 requests exactly once with 20,000 output tokens and recovered all 7,414 free blocks. It recorded 975 batches, peak occupancy of 1,235 blocks, 40.159 simulated seconds, and 39.94 seconds of local wall time.
- **Review:** The replay confirms the intended queue admission behavior and full development parity for the captured workload. Pressure still requires victim selection and recomputation across the scheduler and simulator.
- **Operational evidence:** All checks ran locally using the existing CPU environment and saved reference captures.
- **Limitations:** The current replay check is a local probe. A standalone Phase 03 verification command and complete pressure parity are still pending.
- **Blockers:** None observed.
- **Next action:** Implement request eviction, requeueing, and recomputation with preserved output accounting.
- **Evidence references:** [Scheduler](../simulator/replica_scheduler.py), [focused tests](../tests/test_simulator.py), and [Phase 03 build](build/phase-03-vllm-scheduling-and-kv-cache.md).

## 2026-12-06 15:57 MYT (UTC+08:00) — Phase 03: Preemption and recomputation

- **Status:** `In progress` → `In progress`.
- **Branch:** `feat/baseline-scheduling-and-workload-evaluation`.
- **Authorized scope:** Implement eviction and requeueing after the user's attempt and review. Wire recomputation into request completion so evicted requests can finish with the correct output count.
- **Changes:** Added a scheduling decision carrying the optional batch and ordered victims. The opt-in scheduler frees victims from the remaining decode tail or evicts the current request when necessary. The simulator requeues victims, retries eviction-only decisions, and preserves output counts and first-token time through recomputation.
- **Red:** Before the fix, `.\.venv\Scripts\python.exe -B -m unittest discover -s tests` reported four errors from reading an unset `victim` variable. A probe of pressure call 3 showed the scheduler reallocated blocks to evicted request `6` and returned `Batch(requests=None, ...)`.
- **Green:** After the fix, the development replay matched all 1,222 calls and the pressure replay matched all 14. Call 3 evicted and requeued request `6` with two emitted tokens and 11 free blocks. Call 9 scheduled 225 tokens and advanced the emitted count to three. All six requests finished and all 256 blocks were freed.
- **Refactor:** Kept the batch-only scheduler interface for existing callers and used the decision interface in the simulator where evictions can be applied and observed.
- **Verification:** `.\.venv\Scripts\python.exe -B -m unittest discover -s tests` passed all 42 tests. `.\.venv\Scripts\python.exe -B harness/phase-02-helper/verify_phase_02_workload.py` completed all 1,000 requests and 20,000 output tokens with zero remaining blocks. Two Python stdin probes through `.\.venv\Scripts\python.exe -B -` verified both arrival-driven traces and an independent predictor-driven development run. The latter completed 1,000 requests and 20,000 outputs in 975 batches, recovered all 7,414 blocks, and took 45.27 seconds locally. `git diff --check` passed.
- **Review:** Focused tests cover multi-victim ordering, self-preemption with an empty batch, eventual completion, and preservation of the first-token timestamp.
- **Operational evidence:** All verification ran locally with the saved reference traces and CPU predictor.
- **Limitations:** The two trace comparisons used a local probe. The standalone verification command is still pending.
- **Blockers:** None observed.
- **Next action:** Package the arrival-driven replay and independent CPU run as a standalone Phase 03 verification command.
- **Evidence references:** [Decision](../simulator/models.py), [scheduler](../simulator/replica_scheduler.py), [simulator](../simulator/simulator.py), [tests](../tests/test_simulator.py), and the reference capture entries above.

## 2026-12-06 16:51 MYT (UTC+08:00) — Phase 03: Standalone verification command

- **Status:** `In progress` → `In progress`.
- **Branch:** `feat/baseline-scheduling-and-workload-evaluation`.
- **Authorized scope:** Implement the standalone Phase 03 verifier for both captured traces and the independent predictor run.
- **Changes:** Added `harness/phase-03-helper/verify_phase_03.py`. It reads each manifest and CSV, replays recorded arrivals, reports the first differing decision field, and runs the development workload independently on the CPU predictor. Documented the invocation and capture directory overrides in the build.
- **Red:** A deliberately altered pressure trace replaced victim `6` with victim `5` at call 3. The verifier exited 1 and identified `preempted_ids` on call 3. The first attempt to create an on-disk scratch copy hit Windows access restrictions. The successful check used an in-memory copy.
- **Green:** `.\.venv\Scripts\python.exe -B harness/phase-03-helper/verify_phase_03.py` exited 0. It matched all 14 pressure calls and all 1,222 development calls, recovering 256 and 7,414 blocks respectively. The independent run finished 1,000 requests and 20,000 output tokens in 975 batches and recovered all 7,414 blocks. Local wall time was 40.76 seconds.
- **Refactor:** Reused the Phase 02 CSV loader, cache instrumentation, and existing simulator entry points.
- **Verification:** `.\.venv\Scripts\python.exe -B -m unittest discover -s tests` passed all 42 tests. The negative test ran via `.\.venv\Scripts\python.exe -B -`; `git diff --check` passed after removing trailing whitespace. The Phase 02 workload command passed for the preceding scheduler implementation and was not rerun for this verification helper.
- **Review:** The named command reproduces the decision parity and independent completion checks. Phase closeout review is pending.
- **Operational evidence:** Verification ran offline against the existing capture files. The failed scratch attempt's directory was cleaned up.
- **Limitations:** Results cover the Phase 03 reference workloads. Timing accuracy remains a Phase 04 criterion.
- **Blockers:** None observed.
- **Next action:** Review the Phase 03 acceptance evidence for closeout.
- **Evidence references:** [Standalone verifier](phase-03-helper/verify_phase_03.py), [Phase 03 build](build/phase-03-vllm-scheduling-and-kv-cache.md), and the reference capture entries above.

## 2026-12-06 16:56 MYT (UTC+08:00) — Phase 03: Closeout review

- **Status:** `In progress` → `In progress`.
- **Branch:** `feat/baseline-scheduling-and-workload-evaluation`, observed with `git status --short --branch`.
- **Authorized scope:** Review the implementation and acceptance evidence and rerun the planned local verification. [Phase 03 build](build/phase-03-vllm-scheduling-and-kv-cache.md)
- **Changes:** Recorded closeout evidence and the capture retention finding.
- **Red:** Not applicable to the review. The standalone verification entry preserves the first-mismatch test evidence.
- **Green:** The standalone verifier matched 1,222 development calls and 14 pressure calls. Its independent run completed 1,000 requests and 20,000 output tokens in 975 batches, recovered all 7,414 blocks, and took 48.01 seconds locally.
- **Refactor:** None.
- **Verification:** `.\.venv\Scripts\python.exe -B -m unittest discover -s tests` passed all 42 tests. `.\.venv\Scripts\python.exe -B harness/phase-02-helper/verify_phase_02_workload.py` passed with 1,000 requests, 20,000 outputs, and zero remaining blocks. `.\.venv\Scripts\python.exe -B harness/phase-03-helper/verify_phase_03.py` and `git diff --check` passed. A Python stdin check through `.\.venv\Scripts\python.exe -B -` confirmed the saved configurations and inspected prefill admission, KV growth and release, and the 225-token recompute.
- **Review:** The scheduling, cache, completion, and regression checks satisfy their acceptance criteria for the captured workloads. Closeout sign-off is pending durable retention of both capture bundles. The verifier defaults currently point inside the ignored `.venv/` tree, which can be removed when recreating the environment.
- **Operational evidence:** `git check-ignore -v` confirmed that both capture bundles are excluded by `.gitignore`. Both are readable in the current workspace.
- **Limitations:** The review used the saved Modal captures. Predictor timing accuracy remains a Phase 04 criterion.
- **Blockers:** Preserve both reference manifests and JSONL traces outside the virtual environment and record their location.
- **Next action:** Archive the development and pressure capture bundles in a durable project location and verify they replay using the documented capture path options.
- **Evidence references:** [Capture requirement](build/phase-03-vllm-scheduling-and-kv-cache.md#implementation-sequence), [verifier](phase-03-helper/verify_phase_03.py), and the saved capture locations and Modal runs in the reference capture entry above.

## 2026-12-06 17:01 MYT (UTC+08:00) — Phase 03: Closeout review retention correction

- **Status:** `In progress` → `In progress`.
- **Branch:** `feat/baseline-scheduling-and-workload-evaluation`.
- **Authorized scope:** Review the storage requirement after the user asked whether Phase 04 can reuse the existing capture paths.
- **Changes:** Removed the archive blocker from the summary. This supersedes the retention finding and next action in the 16:56 closeout review. The approved build requires keeping both traces and manifests and leaves their location open.
- **Red:** Not applicable to this review correction.
- **Green:** PowerShell `Get-Item` confirmed that both manifests and both decision traces exist and are readable in their recorded directories.
- **Refactor:** None.
- **Verification:** Read the approved build and checked the four paths with `Get-Item`. The closeout review above records the successful end-to-end run against those same paths.
- **Review:** The existing files satisfy the Phase 03 retention requirement for this workspace. Phase 04 can read their documented paths directly.
- **Operational evidence:** The captures are under the ignored `.venv/` tree, so a new checkout or a virtual environment rebuild may require preserving or recreating them.
- **Limitations:** The working files depend on retaining the current capture directories. An archive is optional for portability.
- **Blockers:** None observed.
- **Next action:** Use the recorded acceptance evidence for Phase 03 closeout.
- **Evidence references:** [Phase 03 build](build/phase-03-vllm-scheduling-and-kv-cache.md), the 16:56 closeout review, and the reference capture paths recorded above.

## 2026-12-06 17:08 MYT (UTC+08:00) — Phase 03: Closeout accepted

- **Status:** `In progress` → `Complete`.
- **Branch:** `feat/baseline-scheduling-and-workload-evaluation`, observed with `git status --short --branch`.
- **Authorized scope:** The user confirmed Phase 03 was done after reviewing the acceptance results and capture retention decision.
- **Changes:** Updated the Phase 03 status and recorded the accepted handoff.
- **Red:** Not applicable to status reconciliation. Earlier entries retain the observed failures and mismatch checks.
- **Green:** The closeout review recorded exact parity across 1,222 development and 14 pressure decisions. The independent predictor run completed 1,000 requests, generated 20,000 output tokens, and recovered all 7,414 blocks.
- **Refactor:** None.
- **Verification:** Reviewed the 16:56 closeout evidence and 17:01 retention correction. `Test-Path -LiteralPath ... -PathType Leaf` confirmed both capture directories still contain their manifest and decision trace. `git diff --check` passed. The unit suite, Phase 02 regression, and standalone verifier were run in the closeout review and were not rerun for this status entry.
- **Review:** The user confirmed closeout. The verified parity covers the captured configurations and workloads.
- **Operational evidence:** The two capture bundles remain in their documented `.venv/phase-03-modal/` directories for reuse in this workspace.
- **Limitations:** Predictor timing accuracy and held-out performance are Phase 04 work. A new checkout or environment rebuild may require preserving or recreating the captures.
- **Blockers:** None.
- **Next action:** Await the user's direction for Phase 04.
- **Evidence references:** [Phase 03 build](build/phase-03-vllm-scheduling-and-kv-cache.md), [phase context](context/phase-03-vllm-scheduling-and-kv-cache-context.md), and the closeout review above.

## 2026-12-07 05:04 MYT (UTC+08:00) — Phase 04: Closeout accepted

- **Status:** `In progress` → `Complete`. This is the first Phase 04 entry in the build log and reconciles the earlier implementation and acceptance evidence.
- **Branch:** `feat/baseline-scheduling-and-workload-evaluation`, observed with `git status --short --branch`.
- **Authorized scope:** Compare the simulator with the pinned vLLM engine on a fresh 1,000-request workload, using recorded engine queue-entry offsets and the thresholds in the [Phase 04 build](build/phase-04-held-out-timing-validation.md). After reviewing the closeout evidence, the user confirmed this build-log update.
- **Changes:** The phase added buffered timing capture, separate scheduling and KV-cache diagnostics, workload generation, and a batch-shape timing correction frozen before the seed-406 evaluation.
- **Red:** The original seed-404 scoring run passed decision parity and missed inter-token gap and end-to-end latency limits. On the fresh seed-406 captures, the original predictor again missed both inter-token gap limits in all three runs. The baseline command below exited 1. [Original report archive](../artifacts/phase-04/archive/early-experiments.zip) · [Seed-406 baseline](../artifacts/phase-04/report-406-baseline.json)
- **Green:** The frozen correction met every timing limit in all three seed-406 runs. The diagnostic replay matched 602, 613, and 591 scheduling calls, respectively. Each independent simulation completed 1,000 requests, produced all 18,386 expected tokens, and restored all 7,399 effective KV blocks.
- **Refactor:** Archived superseded captures and exploratory helpers after verifying their checksums. Refit from the restored calibration archive reproduced the frozen correction and development scores exactly. Offline rescoring after cleanup reproduced the saved timing errors.
- **Verification:** The 2026-12-07 closeout reran the candidate scorer and reproduced the retained report, apart from local wall times. The unit suite passed all 46 tests. The Phase 02 workload regression and Phase 03 development and pressure verifier passed. Both ZIP archives passed integrity checks, and `git diff --check` passed.
- **Review:** The seed-406 workload digest differs from every development input in the frozen protocol. Worst absolute errors across the three accepted runs were 2.94% median and 3.09% p95 TTFT, 16.49% median and 20.33% p95 inter-token gap, 18.22% median and 22.30% p95 end-to-end latency, and 0.13% output throughput.
- **Operational evidence:** The retained manifests identify the pinned engine configuration on A100 SXM4. The timing collector's median slowdown was 0.17% against a 2% limit. `git check-ignore -v -- artifacts/phase-04/report-406.json` confirmed the generated artifacts are ignored.
- **Limitations:** The acceptance evidence covers the pinned single-replica setup and this workload distribution. Closeout revalidated the saved captures offline. A fresh checkout needs the local `artifacts/phase-04/` directory restored before offline scoring or refitting.
- **Blockers:** None observed.
- **Next action:** Await the user's direction after closeout.
- **Evidence references:** [Phase 04 build](build/phase-04-held-out-timing-validation.md), [phase context](context/phase-04-held-out-timing-validation-context.md), [frozen candidate](../artifacts/phase-04/frozen-406.json), and [accepted report](../artifacts/phase-04/report-406.json).

```powershell
.\.venv\Scripts\python.exe -B harness/phase-04-helper/compare_timing.py score --freeze artifacts/phase-04/frozen.json --csv data/workloads/phase-04-held-out-406.csv --capture artifacts/phase-04/held-out-406 --report artifacts/phase-04/report-406-baseline.json
.\.venv\Scripts\python.exe -B harness/phase-04-helper/refine_timing.py score --csv data/workloads/phase-04-held-out-406.csv --capture artifacts/phase-04/held-out-406 --candidate artifacts/phase-04/frozen-406.json --report .venv/phase04-closeout-20261207.json
.\.venv\Scripts\python.exe -B -m unittest discover -s tests
.\.venv\Scripts\python.exe -B harness/phase-02-helper/verify_phase_02_workload.py
.\.venv\Scripts\python.exe -B harness/phase-03-helper/verify_phase_03.py
git diff --check
```

## 2026-12-17 17:26 MYT (UTC+08:00) — Phase 05: Closeout accepted

- **Status:** `In progress` → `Complete`. This is the first Phase 05 entry in the log. It records the previously implemented capture and the approved closeout.
- **Branch:** `feat/v1-baseline`, observed with `git status --short --branch`.
- **Authorized scope:** Capture a mixed FCFS step from the pinned vLLM V1 engine on a single Modal A100-SXM4-80GB. The user reviewed the evidence and explicitly authorized recording the closeout. [Phase build](build/phase-05-v1-fcfs-reference.md)
- **Changes:** Added the Modal capture runner. It records the installed wheel, effective engine configuration, and per-call schedule, emissions, completions, and KV state. [Capture runner](phase-05-helper/capture_v1.py)
- **Red:** Not applicable as a planned red check. During implementation, one GPU run returned a Torch value that the local client could not deserialize. After switching to JSON, the capture command saved both files and then exited 1 because the local verifier expected `FLASH_ATTN` and the captured V1 backend reported `FLASH_ATTN_VLLM_V1`.
- **Green:** After correcting the expected backend name, the offline verifier passed on the saved capture. All four calls matched the expected selections and emissions. B retained 63 computed prompt tokens on call 2 and first emitted on call 3. A and B completed once with four and two outputs, respectively, and the engine recovered all 7,521 usable KV blocks.
- **Refactor:** Switched the Modal return payload to JSON so the local capture client can read it without Torch. The saved capture produced with JSON passed offline verification.
- **Verification:** The original capture used `.\.venv\Scripts\python.exe -X utf8 -B -m modal run harness/phase-05-helper/capture_v1.py --output-dir .venv/phase-05-modal/fcfs-smoke` from the repository root. The closeout review loaded the saved manifest and JSONL, matched the commit, wheel version, GPU, image, model revision, and engine options against the runner, confirmed the wheel checksum was recorded, and ran `verify_configuration` and `verify_trace` on the saved files. `.\.venv\Scripts\python.exe -B -m unittest discover -s tests` passed all 46 tests and `git diff --check` passed.
- **Review:** Technical acceptance was verified from the saved artifacts, and the user completed the learning review and approved this entry.
- **Operational evidence:** The manifest records image and wheel provenance and shows 7,522 configured blocks with 7,521 initially free. `git check-ignore .venv/phase-05-modal/fcfs-smoke/manifest.json` confirmed workspace-local capture storage.
- **Limitations:** The corrected verifier was exercised offline. A fresh Modal invocation with that correction was skipped because the saved trace and manifest were available and passed the closeout checks. A fresh checkout needs the capture restored or recreated. Evidence here covers the four-call FCFS case. Simulator parity, KV pressure, and timing remain later work.
- **Blockers:** None observed for Phase 05.
- **Next action:** Await explicit Phase 06 approval. Its first planned check replays the saved four calls on CPU. [Roadmap](../PLANS.md#v1-fcfs-baseline)
- **Evidence references:** [Phase context](context/phase-05-v1-fcfs-reference-context.md), [manifest](../.venv/phase-05-modal/fcfs-smoke/manifest.json), and [decision trace](../.venv/phase-05-modal/fcfs-smoke/decisions.jsonl).

## 2026-12-19 17:54 MYT (UTC+08:00) — Phase 06: Technical closeout

- **Status:** `In progress` → `Complete`. First Phase 06 log entry. The phase was authorized and started on 2026-12-17.
- **Branch:** `feat/v1-baseline`, observed with `git status -sb`.
- **Authorized scope:** CPU parity for the captured ample-KV FCFS case and an independent one-slot fixture. The user requested final review and closeout. [Phase build](build/phase-06-v1-fcfs-replay.md)
- **Changes:** Added V1 request and batch state, scheduler-owned FCFS queues, chunked prefill under a shared token budget, and V1 dispatch and completion through the shared simulator. Added two independently runnable CPU checks. [Scheduler](../simulator/replica_scheduler.py) · [Simulator](../simulator/simulator.py) · [Harness](phase-06-helper/verify_v1.py)
- **Red:** During implementation, `.\.venv\Scripts\python.exe -B harness/phase-06-helper/verify_v1.py --check smoke` exited 1 on call 2 with the legacy scheduler. It selected one token for A and omitted B's expected 63 prompt tokens.
- **Green:** The same smoke command matched all four calls and all three state boundaries. A completed with four outputs and B with two, with first emissions on calls 1 and 3. All 7,521 usable blocks were recovered. The queue command verified five batches, admission in A, B, C order, one completion per request, and recovery of all 16 blocks.
- **Refactor:** Split legacy and V1 dispatch and completion within the shared event loop. Closeout reran both Phase 06 checks and the legacy regressions after that integration.
- **Verification:** Ran the commands below from the repository root. The unit suite passed 46 tests. Phase 02 completed 1,000 requests and generated 20,000 outputs. Phase 03 matched 14 pressure and 1,222 development calls, and its predictor run completed 1,000 requests and drained KV. Phase 04 passed all three seed-406 runs. Comparing the fresh report with the accepted report showed differences only in the three local wall-time fields. In memory, increasing B's expected block count on smoke call 2 and reversing waiting order on queue call 2 each returned status 1 with the expected call, boundary and field. Patching the capture loader to fail confirmed queue-check independence. Separate V1 runs detected stranded waiters and running requests with insufficient cache.
- **Review:** Both approved acceptance checks passed. The working-tree whitespace check passed. A broader `git diff --check 9076be4` found one committed trailing space at `simulator/replica_scheduler.py:192`. This is a style follow-up. The interactive learning review is separate from technical acceptance.
- **Operational evidence:** Reused the saved Phase 05 capture. `git check-ignore .venv/phase-05-modal/fcfs-smoke/manifest.json` confirmed workspace-local storage. The harness checks final queues, active batch, pending events and KV ownership.
- **Limitations:** A fresh checkout needs the Phase 05 capture restored or recreated for smoke. No new GPU run was required. V1 replay uses fixed-duration batches and direct timestamp and output counts. A successful V1 fixture followed by `Simulator.get_metrics()` raised `AttributeError` because the metrics function reads the legacy request phase. V1 metrics integration, timing validation, KV pressure, recomputation and development-scale parity remain outside this acceptance.
- **Blockers:** None within Phase 06.
- **Next action:** Finish the Phase 06 learning review. Phase 07 requires separate approval.
- **Evidence references:** [Phase context](context/phase-06-v1-fcfs-replay-context.md), [saved decision trace](../.venv/phase-05-modal/fcfs-smoke/decisions.jsonl), and [legacy seed-406 rescore](../.venv/phase06-closeout-legacy-406.json).

```powershell
.\.venv\Scripts\python.exe -B harness/phase-06-helper/verify_v1.py --check smoke
.\.venv\Scripts\python.exe -B harness/phase-06-helper/verify_v1.py --check queue
.\.venv\Scripts\python.exe -B -m unittest discover -s tests
.\.venv\Scripts\python.exe -B harness/phase-02-helper/verify_phase_02_workload.py
.\.venv\Scripts\python.exe -B harness/phase-03-helper/verify_phase_03.py
.\.venv\Scripts\python.exe -B harness/phase-04-helper/refine_timing.py score --csv data/workloads/phase-04-held-out-406.csv --capture artifacts/phase-04/held-out-406 --candidate artifacts/phase-04/frozen-406.json --report .venv/phase06-closeout-legacy-406.json
git diff --check
```

## 2026-12-20 21:03 MYT (UTC+08:00) — Phase 07: Technical closeout

- **Status:** `In progress` → `Complete`. First Phase 07 entry. The user authorized implementation on 2026-12-20 and approved recording technical closeout the same day.
- **Branch:** `feat/v1-baseline`, observed with `git status --short --branch`.
- **Authorized scope:** [Phase 07 build](build/phase-07-v1-kv-cache-and-preemption.md). Physical allocation, FCFS preemption and recomputation, and matched-arrival CPU replay with prefix caching disabled.
- **Changes:** Added physical block tables and references, tail-victim preemption, requeue and allocation retries, and a V1 capacity check before execution. Extended the [collector](phase-07-helper/capture_v1.py) and [replay harness](phase-06-helper/verify_v1.py) for constrained and development workloads. Implementation commits include `8994551`, `702b561`, `5579dcc`, `9f6e21f` and `54e24dc`. The development harness and context edits were in the worktree at closeout.
- **Red:** The `blocks` command below initially exited 1 on call 6 because token counts could not distinguish two allocation histories. The `pressure` command exited 1 on call 2 at `after_schedule.selected`. The CPU selected no work while vLLM scheduled one token for A. Focused checks also exposed assignment after self-preemption and immediate readmission of a victim.
- **Green:** The same `blocks` check verified growth at token 17, unchanged ownership and free order on rejection, reverse release and recovery of 7,521 blocks. All five pressure calls matched. B lost its block on call 2, retained its first output and simulated first-token time, and resumed on call 4 with 16 repeated tokens out of 17 scheduled. Both requests finished with three outputs and both blocks returned.
- **Refactor:** V1 snapshots now read the shared physical allocator. Smoke, pressure and development use one replay loop. The legacy allocator remains available to the earlier scheduler paths.
- **Verification:** Ran the commands below. Smoke matched four calls and queue passed five batches with all 16 blocks recovered. Development matched all 1,156 calls at the three recorded boundaries. All 1,000 requests completed exactly once with 20,000 outputs, queues and events drained, and all 7,499 usable blocks returned. The unit suite passed 46 tests. Phase 02 completed 1,000 requests. Phase 03 matched 14 pressure and 1,222 development calls and drained its 1,000-request predictor run. Phase 04 passed all three seed-406 runs. Comparing the parsed [fresh report](../.venv/phase07-closeout-legacy-406.json) with the [accepted report](../artifacts/phase-04/report-406.json) after removing each pair's `wall_seconds` yielded exact equality.
- **Review:** After correcting retry and admission logic, focused CPU fixtures verified self-preemption, two victims in tail order, blocked head-of-queue admission and chunked recomputation without early emission. With 64 KV slots, 32 prompt tokens plus 33 outputs completed and 32 plus 34 failed before any batch. An in-memory change to B's expected block count produced the call 1 `after_step.requests.b.blocks` diagnostic. The working-tree whitespace check passed. The user closed cosmetic findings without further work and approved technical closeout.
- **Operational evidence:** A connection failure preceded the successful [pressure run](https://modal.com/apps/brendansong04/main/ap-fPV60SrpMmcK00vKfJzK3r). Development startup first failed resolving a local CSV path in the container. Moving resolution to the local entrypoint fixed it. A subsequent attempt rejected a PCIe GPU. The [successful run](https://modal.com/apps/brendansong04/main/ap-vdL5aQsunV6YqDqK3ny9NR) used the pinned A100-SXM4-80GB. Both successful jobs exited 0 with an NCCL process-group shutdown warning. Git ignore checks confirmed workspace-local capture manifests.
- **Limitations:** A fresh checkout requires restored or recreated captures. Development observed zero preemptions. The constrained trace provides that evidence. The infeasibility diagnostic is local and the pinned engine's response to individually impossible requests remains unverified. Fixed-duration replay establishes scheduling and KV parity only. Timing validation and prefix caching remain outside acceptance.
- **Blockers:** None within Phase 07.
- **Next action:** Conduct the separate learning review. Phase 08 requires explicit user approval.
- **Evidence references:** [Phase context](context/phase-07-v1-kv-cache-and-preemption-context.md), [pressure manifest](../.venv/phase-07-modal/pressure/manifest.json), [pressure decisions](../.venv/phase-07-modal/pressure/decisions.jsonl), [development manifest](../.venv/phase-07-modal/development/manifest.json), [development decisions](../.venv/phase-07-modal/development/decisions.jsonl).

```powershell
.\.venv\Scripts\python.exe -X utf8 -B -m modal run harness/phase-07-helper/capture_v1.py --scenario pressure --output-dir .venv/phase-07-modal/pressure
.\.venv\Scripts\python.exe -X utf8 -B -m modal run harness/phase-07-helper/capture_v1.py --scenario development --output-dir .venv/phase-07-modal/development
.\.venv\Scripts\python.exe -B harness/phase-06-helper/verify_v1.py --check blocks
.\.venv\Scripts\python.exe -B harness/phase-06-helper/verify_v1.py --check smoke
.\.venv\Scripts\python.exe -B harness/phase-06-helper/verify_v1.py --check queue
.\.venv\Scripts\python.exe -B harness/phase-06-helper/verify_v1.py --check pressure
.\.venv\Scripts\python.exe -B harness/phase-06-helper/verify_v1.py --check development
.\.venv\Scripts\python.exe -B -m unittest discover -s tests
.\.venv\Scripts\python.exe -B harness/phase-02-helper/verify_phase_02_workload.py
.\.venv\Scripts\python.exe -B harness/phase-03-helper/verify_phase_03.py
.\.venv\Scripts\python.exe -B harness/phase-04-helper/refine_timing.py score --csv data/workloads/phase-04-held-out-406.csv --capture artifacts/phase-04/held-out-406 --candidate artifacts/phase-04/frozen-406.json --report .venv/phase07-closeout-legacy-406.json
git diff --check
```

## 2026-12-30 13:00 MYT (UTC+08:00) — Phase 08: Technical closeout

- **Status:** `In progress` → `Complete`. First Phase 08 entry. The user authorized implementation on 2026-12-21 and approved recording closeout on 2026-12-30.
- **Branch:** `feat/v1-baseline`, observed with `git status --short --branch`.
- **Authorized scope:** [Phase 08 build](build/phase-08-v1-automatic-prefix-caching.md). V1 automatic prefix caching (APC), shared block ownership, eviction and paired reference replay.
- **Changes:** Added a linked free queue, a physical block pool, chained full-block hashes, shared admission and generated-token tracking. Added the [collector](phase-08-helper/capture_v1.py) and [CPU replay](phase-08-helper/replay_v1.py) for paired APC-on and APC-off workloads.
- **Red:** With 16-token blocks, focused scheduler runs using 15 prompt tokens and two outputs or 16 prompt tokens and 17 outputs raised `IndexError` when registration indexed past the prompt. Passing only request 0's ID to a batch with two emitting requests advanced both counts and left request 1 without its ID. The next scheduling call failed.
- **Green:** Repeating the two decode runs with supplied IDs yielded 16 and 32 reusable tokens. The focused prefix suite below passed all nine tests, including atomic rejection and retry, partial prefill, same-call sharing and eviction. The 63-, 64- and 65-token prompts reused 48, 48 and 64 tokens respectively.
- **Refactor:** Both APC modes use the same physical pool. Registration extends the preceding block hash. The scheduler validates all required IDs before mutating output histories. Repeated the unit suite and five earlier V1 controls.
- **Verification:** The commands below matched 14 APC-on and 16 APC-off prefix calls and six sharing calls per mode. Replay compared state before scheduling, after scheduling and after execution. Smoke matched four calls, queue passed five batches, blocks recovered 7,521 blocks, pressure matched five calls and development matched 1,156 calls with 1,000 completions and 7,499 blocks recovered. All 62 unit tests passed. Phase 02 completed 1,000 requests. Phase 03 matched 14 pressure and 1,222 development calls and recovered all 7,414 blocks in its predictor run. All three seed-406 runs passed. Parsed [fresh](../.venv/phase08-closeout-legacy-406.json) and [accepted](../artifacts/phase-04/report-406.json) reports were equal after removing only each pair's `wall_seconds`. The whitespace check passed.
- **Review:** The [diagnostic test](../tests/test_phase_08_capture.py) changed a captured computed count from one to two and verified the first mismatch identified call 1, the after-schedule boundary, request, field and both values. The user approved technical closeout.
- **Operational evidence:** Initial Modal connection attempts failed. Retrying with network access completed both [prefix](https://modal.com/apps/brendansong04/main/ap-C8cjmZYFhifJtawjYJnIqg) and [sharing](https://modal.com/apps/brendansong04/main/ap-hZ4LxNNbeLrVtutmlC43H4) runs on the pinned A100-SXM4-80GB. Both exited 0 with an NCCL shutdown warning. A separate event-loop check used each trace's enqueue call minus one as arrival time, one-second batches and captured output IDs at emission. All four runs matched selections, first emission and completion calls, drained events and queues, cleared request tables and restored capacity.
- **Limitations:** Captures are workspace-local and require restoration or regeneration in fresh directories. Replay derives reference counts from ownership and supplies captured output IDs. Fixed-duration checks establish scheduling and cache behavior only. Shared-prefix preemption and 1,000-request APC validation belong to Phase 09.
- **Blockers:** None within Phase 08.
- **Next action:** Phase 09 requires separate user approval.
- **Evidence references:** [Phase context](context/phase-08-v1-automatic-prefix-caching-context.md), [prefix tests](../tests/test_v1_prefix_caching.py), [prefix on](../.venv/phase-08-modal/prefix/apc-on/decisions.jsonl), [prefix off](../.venv/phase-08-modal/prefix/apc-off/decisions.jsonl), [sharing on](../.venv/phase-08-modal/sharing/apc-on/decisions.jsonl), [sharing off](../.venv/phase-08-modal/sharing/apc-off/decisions.jsonl). Each trace has a sibling `manifest.json`.

```powershell
.\.venv\Scripts\python.exe -X utf8 -B -m modal run harness/phase-08-helper/capture_v1.py --scenario prefix --output-dir .venv/phase-08-modal/prefix
.\.venv\Scripts\python.exe -X utf8 -B -m modal run harness/phase-08-helper/capture_v1.py --scenario sharing --output-dir .venv/phase-08-modal/sharing
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p test_v1_prefix_caching.py -v
.\.venv\Scripts\python.exe -B harness/phase-06-helper/verify_v1.py --check prefix
.\.venv\Scripts\python.exe -B harness/phase-06-helper/verify_v1.py --check sharing
.\.venv\Scripts\python.exe -B harness/phase-06-helper/verify_v1.py --check smoke
.\.venv\Scripts\python.exe -B harness/phase-06-helper/verify_v1.py --check queue
.\.venv\Scripts\python.exe -B harness/phase-06-helper/verify_v1.py --check blocks
.\.venv\Scripts\python.exe -B harness/phase-06-helper/verify_v1.py --check pressure
.\.venv\Scripts\python.exe -B harness/phase-06-helper/verify_v1.py --check development
.\.venv\Scripts\python.exe -B -m unittest discover -s tests
.\.venv\Scripts\python.exe -B harness/phase-02-helper/verify_phase_02_workload.py
.\.venv\Scripts\python.exe -B harness/phase-03-helper/verify_phase_03.py
.\.venv\Scripts\python.exe -B harness/phase-04-helper/refine_timing.py score --csv data/workloads/phase-04-held-out-406.csv --capture artifacts/phase-04/held-out-406 --candidate artifacts/phase-04/frozen-406.json --report .venv/phase08-closeout-legacy-406.json
git diff --check
```

## 2027-01-01 00:19 MYT (UTC+08:00) — Phase 09: Technical closeout

- **Status:** `In progress` → `Complete`. First Phase 09 log entry. The user authorized the build on 2026-12-30 and approved recording this closeout after verification.
- **Branch:** `feat/v1-baseline`, observed with `git status --short --branch`.
- **Authorized scope:** [Phase 09 build](build/phase-09-v1-prefix-preemption-and-scale.md). Verify automatic prefix caching during preemption, three controlled development workloads, and one heterogeneous stress workload.
- **Changes:** V1 prefix lookup now includes previously emitted token IDs and reserves the final known token for computation. The [Phase 09 collector](phase-09-helper/capture_v1.py) records physical releases, evictions, and enqueue groups. The [verifier](phase-06-helper/verify_v1.py) compares scheduling, execution, complete output histories, and physical ownership at each boundary.
- **Red:** An in-memory replay of `prefix-pressure --fixture generated-hits` with the old prompt-only lookup diverged on call 37 at `after_schedule.selected`. The reference scheduled 17 tokens for request 2 and the CPU scheduled 33. The first `prefix-development --fixture unrelated` replay also caught zero-based request naming on call 1 before scheduling.
- **Green:** The full `prefix-pressure` check matched 212 calls across five fixtures. Rejected readmission preserved state and succeeded after one block was released. The integrated run preserved the first-token timestamp, completed each request once, and drained events, queues, and block ownership. The fixed generated-token case reused 64 tokens from a 63-token prompt and scheduled 17.
- **Refactor:** Pressure and scale checks share CPU replay. The collector and verifier use the same trial summary logic, with the verifier rebuilding both summaries from their saved traces before checking the frozen choice. No predictor changes were needed.
- **Verification:** All 74 unit tests passed. `prefix-development` matched 633 unrelated, 870 shared-system, and 1,306 long-prefix calls. Each completed 1,000 requests at the target lengths and recovered 7,499, 7,503, and 7,503 blocks respectively. Cross-request reused tokens were 0, 63,488, and 291,264. `prefix-stress` matched 1,376 calls, completed 1,000 requests, and recovered all 512 usable blocks. It matched 42 preemptions, 24,702 evictions, 255 hits, and 40,240 reused tokens, with up to three concurrent owners per block. The seven earlier V1 controls, the Phase 02 workload and Phase 03 reference and predictor checks, and all three Phase 04 seed-406 replays passed. The [fresh seed-406 report](../.venv/phase09-closeout-final-406-4960.json) equals the [accepted report](../artifacts/phase-04/report-406.json) after excluding only `wall_seconds`.
- **Review:** R1–R7 were resolved. Regression tests catch changed output histories, incorrect per-admission computed progress, reordered running queues on rejection, trailing idle calls, invalid block IDs and missing emissions, altered capacity qualification, and recomputation lost across repeated preemptions. The user completed the learning reviews separately and authorized recording technical closeout.
- **Operational evidence:** The [pressure](https://modal.com/apps/brendansong04/main/ap-AZfNE71XfttgGjZR41Hkem), [development](https://modal.com/apps/brendansong04/main/ap-fR3XRAEv8rzrVWzl5vFsFr), and [stress](https://modal.com/apps/brendansong04/main/ap-MkAesKyKg3hZVHKA1dFyTz) captures completed on the pinned A100-SXM4-80GB. Earlier attempts encountered connection and worker startup failures, and the hardware check rejected one PCIe allocation. Both stress trials qualified. The [selection record](../.venv/phase-09-modal/prefix-stress/selection.json) froze 512 usable blocks before CPU comparison using the largest qualifying capacity rule.
- **Limitations:** No fixture exercised batchless redispatch. The selected stress run had no repeated victims. The focused pressure fixture and the synthetic accounting regression cover repeated preemption. Replay uses recorded enqueue groups and output IDs. The decision checks do not establish timing accuracy. Captures are workspace-local.
- **Blockers:** None within Phase 09.
- **Next action:** Phase 10 requires separate approval.
- **Evidence references:** [Phase context](context/phase-09-v1-prefix-preemption-and-scale-context.md), [pressure captures](../.venv/phase-09-modal/prefix-pressure/), [development captures](../.venv/phase-09-modal/prefix-development/), and [stress captures](../.venv/phase-09-modal/prefix-stress/). Pressure fixture capacities in shared-release, surviving-hits, generated-hits, evicted-hits, and repeated order were 6, 8, 7, 7, and 6 usable blocks. The stress root preserves both the 512- and 256-block trials.

```powershell
.\.venv\Scripts\python.exe -X utf8 -B -m modal run harness/phase-09-helper/capture_v1.py --scenario prefix-pressure --output-dir .venv/phase-09-modal/prefix-pressure
.\.venv\Scripts\python.exe -X utf8 -B -m modal run harness/phase-09-helper/capture_v1.py --scenario prefix-development --output-dir .venv/phase-09-modal/prefix-development
.\.venv\Scripts\python.exe -X utf8 -B -m modal run harness/phase-09-helper/capture_v1.py --scenario prefix-stress --output-dir .venv/phase-09-modal/prefix-stress
.\.venv\Scripts\python.exe -B -m unittest discover -s tests
foreach ($check in 'prefix-pressure','prefix-development','prefix-stress','smoke','queue','blocks','pressure','development','prefix','sharing') {
    .\.venv\Scripts\python.exe -B harness/phase-06-helper/verify_v1.py --check $check
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
.\.venv\Scripts\python.exe -B harness/phase-02-helper/verify_phase_02_workload.py
.\.venv\Scripts\python.exe -B harness/phase-03-helper/verify_phase_03.py
.\.venv\Scripts\python.exe -B harness/phase-04-helper/refine_timing.py score --csv data/workloads/phase-04-held-out-406.csv --capture artifacts/phase-04/held-out-406 --candidate artifacts/phase-04/frozen-406.json --report .venv/phase09-closeout-final-406-4960.json
git diff --check
```
