"""Capture Phase 09 pressure fixtures using the pinned Phase 08 environment."""

import gzip
import json
from pathlib import Path
import runpy
import sys

import modal

REMOTE_REFERENCE = "/root/phase08_capture.py"
app = modal.App("phase-09-vllm-v1-prefix-pressure")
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


@app.local_entrypoint()
def capture_pressure(output_dir: str, scenario: str = "prefix-pressure", fixture: str = ""):
    sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]
    from pressure_fixtures import FIXTURES, fixture as build_fixture

    if scenario != "prefix-pressure" or (fixture and fixture not in FIXTURES):
        raise ValueError(f"Unsupported scenario or fixture: {scenario}/{fixture}")
    root = Path(output_dir)
    targets = [fixture] if fixture else list(FIXTURES)
    if any((root / name).exists() for name in targets):
        raise FileExistsError(f"Use fresh fixture directories under {root}")
    for name in targets:
        workload, options = build_fixture(name)
        payload = json.loads(gzip.decompress(
            capture_on_gpu.remote(name, workload, options)
        ))
        payload["manifest"]["modal_image_id"] = image.object_id
        target = root / name
        target.mkdir(parents=True, exist_ok=False)
        (target / "manifest.json").write_text(
            json.dumps(payload["manifest"], indent=2) + "\n", encoding="utf-8")
        (target / "decisions.jsonl").write_text(
            "".join(json.dumps(record) + "\n" for record in payload["records"]), encoding="utf-8")
        print(f"Wrote {len(payload['records'])} reference calls to {target}")
