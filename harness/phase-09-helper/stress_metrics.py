"""Measure stress coverage from decisions, independently of CPU replay."""

from collections import Counter


REQUIRED = ("preemptions", "evictions", "concurrent_sharing", "hits")


def summarize_stress_trial(records, workload, capacity, initial_free_order):
    """Reconstruct the trial summary and qualification from its decisions."""
    prompt_lengths = {str(row["request_id"]): row["prompt_tokens"] for row in workload}
    output_targets = {str(row["request_id"]): row["output_tokens"] for row in workload}
    victims = Counter()
    furthest_progress = {}
    pending_resumptions = set()
    totals = Counter()
    completed = Counter()
    correct_output_lengths = True
    witnesses = {}
    calls = 0
    final = None
    for calls, record in enumerate(records, 1):
        call = record["step"]
        final = record["after_step"]
        before = record["before_schedule"]["requests"]
        after = record["after_schedule"]["requests"]
        for request, count in record["completed"].items():
            completed[request] += 1
            if count != output_targets.get(request):
                correct_output_lengths = False
        for release in record["releases"]:
            victim = release["victim"]
            victims[victim] += 1
            # Keep earlier progress even if the request is preempted during recomputation.
            furthest_progress[victim] = max(furthest_progress.get(victim, 0),
                                            before[victim]["computed_tokens"])
            pending_resumptions.add(victim)
            totals["preemptions"] += 1
            witnesses.setdefault("preemptions", call)
        if record["evictions"]:
            totals["evictions"] += len(record["evictions"])
            witnesses.setdefault("evictions", call)
        owners = Counter(block for request in after.values()
                         for table in request["block_ids"] for block in table)
        totals["peak_owners"] = max(totals["peak_owners"], max(owners.values(), default=0))
        if any(count > 1 for count in owners.values()):
            totals["concurrent_sharing"] += 1
            witnesses.setdefault("concurrent_sharing", call)
        for request, scheduled in record["selected"]:
            status = before[request]["status"]
            if status not in ("WAITING", "PREEMPTED"):
                continue
            reused = after[request]["computed_tokens"] - scheduled
            if reused > 0:
                totals["hits"] += 1
                totals["reused_tokens"] += reused
                witnesses.setdefault("hits", call)
                known = prompt_lengths[request] + before[request]["output_tokens"]
                if reused < ((known - 1) // 16) * 16:
                    totals["partial_hits"] += 1
            if status == "PREEMPTED":
                if request not in pending_resumptions:
                    raise ValueError(f"prefix-stress call {call} after_schedule.{request}.resumption mismatch\n"
                                     "Expected a preceding preemption\nActual   <missing>")
                totals["resumptions"] += 1
                totals["resumptions_with_reuse"] += reused > 0
                totals["resumptions_with_recomputation"] += reused < furthest_progress[request]
                pending_resumptions.remove(request)
    totals["repeated_victims"] = sum(count > 1 for count in victims.values())
    totals["completed_once"] = sum(count == 1 for count in completed.values())
    fields = (*REQUIRED, "partial_hits", "reused_tokens", "repeated_victims", "resumptions",
              "resumptions_with_reuse", "resumptions_with_recomputation", "peak_owners", "completed_once")
    qualifies = (
        correct_output_lengths
        and completed == Counter(dict.fromkeys(output_targets, 1))
        and final is not None
        and not (final["running"] or final["waiting"] or final["requests"])
        and final["free_blocks"] == capacity
        and Counter(final["free_order"]) == Counter(initial_free_order)
        and all(gate in witnesses for gate in REQUIRED)
    )
    return dict(capacity=capacity, calls=calls, qualifies=qualifies,
                counts={name: totals[name] for name in fields}, witnesses=witnesses)
