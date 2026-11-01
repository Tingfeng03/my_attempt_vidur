# Phase 00 context: baseline verification

## Decisions and boundaries

- **Standalone predictor.** The user chose a project that does not require a
  Vidur checkout at runtime. The current predictor trains from copied profiling
  data and the project retains upstream attribution and license. This replaces
  the earlier exploratory approach of importing the sibling checkout. Sources:
  predictor integration discussion, [README](../../README.md), and
  [predictor implementation](../../simulator/predictor.py).
- **Token convention.** The user selected Vidur's convention: prefill completion
  counts the first output token; the next decode step reserves cache for the
  token it processes. This affects expected batch counts and cache observations.
  Sources: integration-plan decision and [simulator](../../simulator/simulator.py).
- **Predictor interpretation.** Timing is estimated from profiling data, not
  measured on hardware during the simulation. The selected fixed training
  settings and omitted timing components limit comparisons with Vidur or a real
  system. Source: [README predictor section](../../README.md#predictor).

## Evidence boundaries and unresolved matters

- The user stated phase 00 was done and subsequently requested verification.
  The [build log](../build-log.md) records the observed checks and environment;
  their results do not establish predictive accuracy on hardware. No
  discrepancy was observed in the sample's documented reporting.
- The [phase 00 build plan](../build/phase-00-baseline-verification.md) remains
  the source of scope and planned checks, and still says `Not started`. Status
  reconciliation and handoff review remain open. No phase 01 scope has been
  established; do not infer it from the successful baseline checks.
