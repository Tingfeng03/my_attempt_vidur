"""Capture Phase 09 fixtures using the pinned Phase 08 environment."""

import gzip
import json
from pathlib import Path
import runpy
import sys

import modal

REMOTE_REFERENCE = "/root/phase08_capture.py"
app = modal.App("phase-09-vllm-v1-prefix-caching")
image = None
if modal.is_local():
    ROOT = Path(__file__).resolve().parents[2]
    reference = ROOT / "harness/phase-08-helper/capture_v1.py"
    image = runpy.run_path(str(reference))["image"].add_local_file(str(reference), REMOTE_REFERENCE)


@app.function(image=image, gpu="A100-80GB", timeout=900,
              secrets=[modal.Secret.from_name("phase-03-huggingface")])
def capture_on_gpu(name, workload, options):
    reference = runpy.run_path(REMOTE_REFERENCE, run_name="phase08_capture")
    return reference["run_reference"](name, workload, None, True, options)


def save_capture(target, payload):
    payload["manifest"]["modal_image_id"] = image.object_id
    target.mkdir(parents=True, exist_ok=False)
    (target / "manifest.json").write_text(
        json.dumps(payload["manifest"], indent=2) + "\n", encoding="utf-8")
    with (target / "decisions.jsonl").open("w", encoding="utf-8") as stream:
        for record in payload["records"]:
            stream.write(json.dumps(record) + "\n")
    print(f"Wrote {len(payload['records'])} reference calls to {target}")


def capture_stress(root):
    from collections import Counter
    from stress_fixture import TRIAL_CAPACITIES, stress_fixture, stress_options
    from stress_metrics import REQUIRED, stress_metrics

    workload, options = stress_fixture()
    root.mkdir(parents=True, exist_ok=False)
    expected = Counter((str(row["request_id"]), row["output_tokens"]) for row in workload)
    eligible = []
    trials = []
    digest = None
    for capacity in TRIAL_CAPACITIES:
        target = root / str(capacity)
        payload = json.loads(gzip.decompress(
            capture_on_gpu.remote("prefix-stress", workload, stress_options(options, capacity))
        ))
        save_capture(target, payload)
        current = payload["manifest"]["workload_sha256"]
        if digest is not None and current != digest:
            raise RuntimeError("Workload changed between stress capacity trials")
        digest = current
        metrics = stress_metrics(payload["records"], workload)
        completions = Counter(pair for record in payload["records"] for pair in record["completed"].items())
        final = payload["records"][-1]["after_step"]
        drained = not (final["running"] or final["waiting"] or final["requests"])
        qualifies = (expected == completions and drained and final["free_blocks"] == capacity
                     and all(metrics["counts"][gate] for gate in REQUIRED))
        trials.append(dict(capacity=capacity, calls=len(payload["records"]), qualifies=qualifies, **metrics))
        if qualifies:
            eligible.append(capacity)
        print(f"Trial with {capacity} usable blocks has coverage {metrics['counts']}", flush=True)
    selection = dict(workload_sha256=digest, trials=trials,
                     selected_capacity=max(eligible) if eligible else None,
                     rationale="Select the largest trial capacity that completes and drains every request "
                               "with preemption, eviction, concurrent ownership, and prefix reuse.")
    (root / "selection.json").write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    if not eligible:
        raise RuntimeError("No pinned stress capacity met the coverage gates")


@app.local_entrypoint()
def capture(output_dir: str, scenario: str = "prefix-pressure", fixture: str = ""):
    sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]
    root = Path(output_dir)
    if scenario == "prefix-stress":
        if fixture:
            raise ValueError("Stress selects capacity from its pinned trials")
        capture_stress(root)
        return
    if scenario == "prefix-pressure":
        from pressure_fixtures import FIXTURES, fixture as build_fixture

        targets = FIXTURES
    elif scenario == "prefix-development":
        from development_fixtures import SCENARIOS, development_fixture

        targets = SCENARIOS
    else:
        raise ValueError(f"Unsupported scenario: {scenario}")
    if fixture and fixture not in targets:
        raise ValueError(f"Unsupported scenario or fixture: {scenario}/{fixture}")
    targets = [fixture] if fixture else targets
    if any((root / name).exists() for name in targets):
        raise FileExistsError(f"Use fresh fixture directories under {root}")
    for name in targets:
        if scenario == "prefix-pressure":
            workload, options = build_fixture(name)
        else:
            workload, options, _ = development_fixture(name)
        payload = json.loads(gzip.decompress(
            capture_on_gpu.remote(name, workload, options)
        ))
        save_capture(root / name, payload)
