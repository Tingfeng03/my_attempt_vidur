# Phase 00: Baseline Verification

**Status:** Completed

## Source inputs

- `AGENTS.md`: phase context, verification, and handoff requirements.
- `README.md`: simulator behavior, predictor assumptions, setup, and commands.
- `requirements.txt`, `simulator/`, `tests/`, and `data/profiling/a100/llama2-7b/`: current implementation, dependencies, tests, and profiling inputs.
- User-approved scope: characterize and verify the existing simulator and predictor against documented behavior.

## Objective and scope

Establish a recorded baseline of the documented simulator and predictor behavior using the existing tests and sample run. Compare observed results with the README and identify discrepancies or verification gaps for human review. Keep any proposed follow-up separate from this phase.

## Non-goals

Do not add features, change simulation or predictor behavior, alter profiling data or dependencies, deploy, or define later phases. Do not treat a passing baseline as proof of predictive accuracy against real hardware.

## Dependencies, components, and decisions

Prerequisites are an approved start, Python 3.10 or newer, and the dependencies in `requirements.txt`. The phase examines `simulator/`, `tests/`, and the bundled profiling inputs; changes to application or test files are not approved by this plan. Create the phase-specific context file only after implementation approval, as required by `AGENTS.md`; record observed progress and verification in `harness/build-log.md` during the approved phase.

Human input is required to resolve any discrepancy, decide whether a newly identified gap warrants a test or behavior change, and approve that work separately. No specific defect or failing test is established by the source documents.

## Approval gate

Obtain explicit approval before beginning this phase. Installing dependencies or accessing credentials or external systems, changing infrastructure, deploying, committing, and pushing require separate authorization. Stop for approval before modifying application code, tests, dependencies, or profiling data.

## Red, green, refactor, and verification

- **Red:** No behavior change is currently specified, so a meaningful failing test is unresolved. If baseline verification identifies a concrete discrepancy, propose the smallest check that demonstrates it and obtain separate approval before adding or running a new failing test.
- **Green:** For this baseline-only phase, run the existing checks and sample; record their actual results. Any implementation to make a new test pass requires separately approved scope.
- **Refactor:** None is planned. Any refactor requires approval and must preserve the approved behavior and scope.
- **Focused checks:** `.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_predictor.py` and `.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_simulator.py`.
- **Broader checks:** `.\.venv\Scripts\python.exe -m unittest discover -s tests` and `.\.venv\Scripts\python.exe -m simulator`. Compare the sample output with the README's stated completion and remaining-allocation reporting; exact timing is not specified.

## Reliability and recovery

Record dependency and Python versions and any unavailable inputs or command failures. Predictor estimates depend on profiling data and versions and are not measured hardware results. If a command fails, preserve its diagnostic evidence, stop short of unapproved fixes, and ask for direction. No external service, credential, deployment, or recovery procedure is established for this phase.

## Acceptance criteria

- Both focused test commands, the full test suite, and the sample command have been attempted, with outcomes recorded.
- Observed sample reporting and any deviations from documented behavior are recorded with references to the relevant source and command.
- Verification limitations and discrepancies are identified without claiming unrun tests or hardware validation.
- Material discoveries are captured in the phase context with provenance, and implementation evidence is recorded in the build log in accordance with `AGENTS.md`.
- No application, test, dependency, or profiling-data changes are made under this baseline scope.

## Evidence and handoff

Before completion, record commands, outcomes, Python and dependency versions, relevant output or diagnostic references, and unresolved discrepancies in the appropriate context and build-log files. Stop and hand off the baseline and open questions for human review; do not begin a follow-up phase without its own approved plan.
