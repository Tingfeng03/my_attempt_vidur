# Minimal inference simulator

This project simulates request arrivals, batching, KV-cache allocation, prefill,
and decode for one Llama 2 7B replica on an A100. A random forest predictor is
trained from local profiling measurements; simulation does not require a GPU.

## Setup and run

From the project root, use Python 3.10 or newer:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m simulator
.\.venv\Scripts\python.exe -m simulator --scenario simultaneous
.\.venv\Scripts\python.exe -m simulator --scenario staggered
```

Use `python -m simulator --profiling-dir PATH` to provide another directory
containing the compatible `mlp.csv` and `attention.csv` files. The default path
is resolved relative to the project, not the current working directory. The
default scenario is `single`. The CLI prints request timestamps, TTFT and
latency, workload throughput, batch membership and token counts, and remaining
KV allocations. Invalid scenario names are rejected before predictor training.
To run the unit tests: `python -m unittest discover -s tests`.
The integration was verified with Python 3.12.6, NumPy 2.5.4, pandas 3.1.0,
and scikit-learn 1.9.1. Results can vary with dependency versions.

## Predictor

At startup, the predictor filters the copied measurements for the selected model,
tensor parallel size 1, and block size 16. It trains separate random forests for
compute operations and prefill/decode attention (64 trees, maximum depth 16,
one worker, seed 42). These estimates are summed for 32 transformer layers.
The first output token is counted at prefill completion. Batches are limited to
128 requests and 4096 scheduled tokens; requests must have positive lengths and
at most 4096 total tokens. KV-cache capacity is a simulation quota, not a model of
all GPU memory. The simulator reports when requests cannot make further progress.

Estimates omit embeddings, final softmax, CPU overhead, and communication. The
copied attention CSV does not include KV-cache-save timings, so their estimate is
zero, as in Vidur's fallback. Fixed training settings and direct predictions may
differ from Vidur's tuned predictor; lookup outside observed profiling ranges is
an extrapolation and should not be treated as a measured result.

The predictor's operation breakdown and feature calculations are adapted from
[Vidur](https://github.com/microsoft/vidur), revision
`abae7f63aa857300f5cdc6f5e0d27860cd24721b`. The copied profiling data and
reference files are from that revision. Vidur's MIT copyright and license notice
is retained in `reference/vidur/LICENSE`.
