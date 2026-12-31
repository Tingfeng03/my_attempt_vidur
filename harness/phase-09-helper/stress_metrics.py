"""Measure stress coverage from decisions, independently of CPU replay."""

from collections import Counter


REQUIRED = ("preemptions", "evictions", "concurrent_sharing", "hits")


def stress_metrics(records, workload):
    prompt_lengths = {str(row["request_id"]): row["prompt_tokens"] for row in workload}
    victims = Counter()
    lost_progress = {}
    totals = Counter()
    completed = Counter()
    witnesses = {}
    for record in records:
        call = record["step"]
        before = record["before_schedule"]["requests"]
        after = record["after_schedule"]["requests"]
        completed.update(record["completed"].keys())
        for release in record["releases"]:
            victim = release["victim"]
            victims[victim] += 1
            lost_progress[victim] = before[victim]["computed_tokens"]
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
                if request not in lost_progress:
                    raise ValueError(f"prefix-stress call {call} after_schedule.{request}.resumption mismatch\n"
                                     "Expected a preceding preemption\nActual   <missing>")
                totals["resumptions"] += 1
                totals["resumptions_with_reuse"] += reused > 0
                totals["resumptions_with_recomputation"] += reused < lost_progress.pop(request)
    totals["repeated_victims"] = sum(count > 1 for count in victims.values())
    totals["completed_once"] = sum(count == 1 for count in completed.values())
    fields = (*REQUIRED, "partial_hits", "reused_tokens", "repeated_victims", "resumptions",
              "resumptions_with_reuse", "resumptions_with_recomputation", "peak_owners", "completed_once")
    return dict(counts={name: totals[name] for name in fields}, witnesses=witnesses)
