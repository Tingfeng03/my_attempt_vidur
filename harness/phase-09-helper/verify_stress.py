"""Verify the selected pinned stress capture and its pressure coverage."""

import json

from capture_v1 import workload_digest
from stress_fixture import TRIAL_CAPACITIES, stress_fixture, stress_options
from stress_metrics import summarize_stress_trial
from verify_development import check_scale_manifest, read_records, validated_records
from verify_pressure import replay_calls


def verify_stress(root, _focus, compare):
    name = "prefix-stress"
    workload, base_options = stress_fixture()
    selection = json.loads((root / "selection.json").read_text(encoding="utf-8"))
    compare(workload_digest(workload, None), selection["workload_sha256"], f"{name} frozen workload")
    compare(list(TRIAL_CAPACITIES), [trial["capacity"] for trial in selection["trials"]],
            f"{name} pinned capacity trials")
    eligible = []
    for declared in selection["trials"]:
        capacity = declared["capacity"]
        label = f"{name} trial {capacity}"
        options = stress_options(base_options, capacity)
        directory = root / str(capacity)
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        check_scale_manifest(name, manifest, workload, options, capacity, compare)
        trace = directory / "decisions.jsonl"
        reference = validated_records(label, read_records(trace), manifest["actual_enqueue_groups"],
                                      workload, compare, require_completion=False)
        observed = summarize_stress_trial(reference, workload, capacity, manifest["initial"]["free_order"])
        compare(observed, declared, label)
        if observed["qualifies"]:
            eligible.append((capacity, observed, manifest, trace, options))
    compare(True, bool(eligible), f"{name} qualifying capacity witness")
    capacity, chosen, manifest, trace, options = max(eligible, key=lambda trial: trial[0])
    compare(capacity, selection["selected_capacity"], f"{name} frozen capacity")
    calls = replay_calls(name, manifest, read_records(trace), workload, options, compare)
    print(f"Stress reference counts {chosen['counts']}")
    print(f"First witness calls {chosen['witnesses']}")
    print(f"{name} matched {calls} calls, completed {len(workload)} requests "
          f"and recovered {capacity} blocks.")
