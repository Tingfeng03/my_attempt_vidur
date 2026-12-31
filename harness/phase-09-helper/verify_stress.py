"""Verify the selected pinned stress capture and its pressure coverage."""

import json

from capture_v1 import workload_digest
from stress_fixture import TRIAL_CAPACITIES, stress_fixture, stress_options
from stress_metrics import REQUIRED, stress_metrics
from verify_development import check_scale_manifest, read_records, validated_records
from verify_pressure import replay_calls


def verify_stress(root, _focus, compare):
    name = "prefix-stress"
    workload, base_options = stress_fixture()
    selection = json.loads((root / "selection.json").read_text(encoding="utf-8"))
    compare(workload_digest(workload, None), selection["workload_sha256"], f"{name} frozen workload")
    compare(list(TRIAL_CAPACITIES), [trial["capacity"] for trial in selection["trials"]],
            f"{name} pinned capacity trials")
    eligible = [trial for trial in selection["trials"] if trial["qualifies"]]
    compare(True, bool(eligible), f"{name} qualifying capacity witness")
    chosen = max(eligible, key=lambda trial: trial["capacity"])
    capacity = chosen["capacity"]
    compare(capacity, selection["selected_capacity"], f"{name} frozen capacity")
    options = stress_options(base_options, capacity)
    directory = root / str(capacity)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    check_scale_manifest(name, manifest, workload, options, capacity, compare)
    trace = directory / "decisions.jsonl"
    reference = validated_records(name, read_records(trace), manifest["actual_enqueue_groups"],
                                  workload, compare)
    metrics = stress_metrics(reference, workload)
    for gate in REQUIRED:
        compare(True, gate in metrics["witnesses"], f"{name} reference coverage.{gate}")
    compare(chosen["counts"], metrics["counts"], f"{name} selected trial counts")
    compare(chosen["witnesses"], metrics["witnesses"], f"{name} selected trial witnesses")
    compare(chosen["calls"], len(manifest["actual_enqueue_groups"]), f"{name} selected trial calls")
    calls = replay_calls(name, manifest, read_records(trace), workload, options, compare)
    print(f"Stress reference counts {metrics['counts']}")
    print(f"First witness calls {metrics['witnesses']}")
    print(f"{name} matched {calls} calls, completed {len(workload)} requests "
          f"and recovered {capacity} blocks.")
