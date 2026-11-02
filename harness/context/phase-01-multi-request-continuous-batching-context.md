# Phase 01 context: multi-request inference and continuous batching

## Starting decisions and boundaries

- The user approved the [phase plan](../build/phase-01-multi-request-continuous-batching.md) and then authorized starting with an explanation, specifying that they will receive no code in that response. The repository's human-led collaboration instructions govern implementation ownership. Sources: user decisions and `AGENTS.md`.
- Phase 00 established that prefill completion produces the first output token and that predictor timings are estimates, not hardware measurements. These affect phase 01 timestamp accounting and interpretation. Sources: [phase 00 context](phase-00-baseline-verification-context.md) and [README](../../README.md#predictor).
- At phase start, event handlers scheduled immediately and the simultaneous-arrival test expected batch sizes `[1, 2, 1]`. The approved same-time eligibility rule superseded that behavior. The simulator now processes all events at a timestamp before scheduling and preserves original arrival/input order in selection. Sources: [phase plan](../build/phase-01-multi-request-continuous-batching.md), [simulator](../../simulator/simulator.py), [scheduler](../../simulator/replica_scheduler.py), and [simulator tests](../../tests/test_simulator.py).
- Scenario selection uses `--scenario`; the default is `single`. Empty workloads have no observation interval or throughput, and zero-length intervals have no throughput. The CLI and metrics APIs expose undefined rates as unavailable or `None`. Sources: [CLI](../../simulator/__main__.py), [metrics](../../simulator/metrics.py), and [README](../../README.md#python-experiment-results).
- Batch records retain immutable snapshots in memory and reset for each run; `completed_requests` accumulates across runs, while `get_metrics()` uses only the most recent successful run. This distinction matters for later experiment tooling and memory evaluation. Sources: [simulator](../../simulator/simulator.py) and [README](../../README.md#python-experiment-results).

## Open matters

- Timing remains predictor-based rather than hardware-calibrated; the baseline has neither cache preemption nor an eviction policy. A workload can stall when capacity prevents progress, and in-memory batch-record cost at larger workload sizes has not been measured. Sources: [README](../../README.md#predictor), [phase plan](../build/phase-01-multi-request-continuous-batching.md), and [simulator](../../simulator/simulator.py).
