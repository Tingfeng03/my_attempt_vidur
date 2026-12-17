# Phase 05 — Capture a pinned V1 FCFS reference

## Reference configuration

- Run the official wheel for commit `42172ad18fbc22c89d0063184e4570cc84186e16` on a single Modal A100-SXM4-80GB. Record the wheel source and hash, Linux base image digest, Modal image ID, software versions, and active engine class. [Pinned source](https://github.com/vllm-project/vllm/tree/42172ad18fbc22c89d0063184e4570cc84186e16)
- Keep the Phase 03 Llama 2 7B model and tokenizer revision, FP16, FlashAttention, eager execution, a 4,096-token context limit, and 16-token KV blocks. Use an in-process V1 engine with FCFS, two sequence slots, and a 64-token budget. Enable chunked prefill and disable prefix caching, speculative decoding, and async scheduling. Use greedy generation with one fixed-length output per request.
- Admit A with a 16-token prompt and four output tokens before call 1. Admit B with a 96-token prompt and two output tokens after A's first emission. Save a manifest and a JSONL trace. Record admissions, selected IDs and token counts, computed and emitted tokens, completions, and KV ownership at the schedule and step boundaries.

## Acceptance

- The engine starts from the identified wheel and exposes its effective limits and usable KV capacity in the manifest.
- The four calls follow this schedule. B retains 63 computed tokens at the end of call 2.

  | Call | Newly admitted | Scheduled tokens | Newly emitted tokens |
  |---|---|---|---|
  | 1 | A | A 16 prompt | A 1 |
  | 2 | B | A 1 decode, B 63 prompt | A 1 |
  | 3 | | A 1 decode, B 33 prompt | A 1, B 1 |
  | 4 | | A 1 decode, B 1 decode | A 1, B 1 |

- A and B each complete once with their declared output counts. The final free-block count equals the initial count and no requests remain resident. Keep the manifest and trace for the next phase's CPU replay.
- Run the existing unit suite and `git diff --check`. Development scale, pressure parity, timing, and scheduling policies have later acceptance gates.

```powershell
.\.venv\Scripts\python.exe -X utf8 -B -m modal run harness/phase-05-helper/capture_v1.py --output-dir .venv/phase-05-modal/fcfs-smoke
.\.venv\Scripts\python.exe -B -m unittest discover -s tests
git diff --check
```
