# Phase 01 context: multi-request inference and continuous batching

## Starting decisions and boundaries

- The user approved the [phase plan](../build/phase-01-multi-request-continuous-batching.md) and then authorized starting with an explanation, specifying that they will receive no code in that response. The repository's human-led collaboration instructions govern implementation ownership. Sources: user decisions and `AGENTS.md`.
- Phase 00 established that prefill completion produces the first output token and that predictor timings are estimates, not hardware measurements. These affect phase 01 timestamp accounting and interpretation. Sources: [phase 00 context](phase-00-baseline-verification-context.md) and [README](../../README.md#predictor).
- The existing event handlers schedule immediately, while the event queue preserves insertion order for equal timestamps. Returning incomplete requests are appended to the waiting list. Consequently, implementing the approved timestamp and original-arrival ordering requires attention to both event batching and waiting-list order; changing only one does not establish the whole contract. Sources: [simulator](../../simulator/simulator.py), [event queue](../../simulator/event_queue.py), and [scheduler](../../simulator/replica_scheduler.py).
- The existing simultaneous-arrival test encodes the earlier behavior, with batch sizes `[1, 2, 1]`. Its expectations will need review against the approved same-time eligibility behavior. Source: [simulator tests](../../tests/test_simulator.py).

## Open matters

- The phase 00 build file says `Completed`, while its context and the build-log summary still say handoff/status reconciliation is pending. Preserve the historical evidence and resolve the documentation discrepancy separately. Sources: [phase 00 plan](../build/phase-00-baseline-verification.md) and [build log](../build-log.md).
- Scenario names, CLI syntax, and empty or zero-duration throughput behavior remain to be decided before the corresponding tests. Source: [phase 01 plan](../build/phase-01-multi-request-continuous-batching.md).
