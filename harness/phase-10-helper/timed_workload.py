"""Run paced intake or replay exact intake with lightweight step timing."""

from time import perf_counter, sleep


def time_workload(engine, scheduler, workload, sampling_params, *, replay=None, intake_counts=None,
                  collect=True):
    if intake_counts is not None and (replay is not None or sum(intake_counts) != len(workload)
                                      or any(count < 0 for count in intake_counts)):
        raise ValueError("Fixed intake must partition the workload and cannot accompany replay")
    original_schedule = scheduler.schedule
    selections = []
    records = []
    output_counts = {}
    cursor = 0
    step = 0

    def observe_schedule():
        result = original_schedule()
        selections.append([[key, count] for key, count in result.num_scheduled_tokens.items()])
        return result

    if collect:
        scheduler.schedule = observe_schedule
    started = perf_counter()
    try:
        while cursor < len(workload) or engine.has_unfinished_requests():
            if intake_counts is not None:
                limit = cursor + (intake_counts[step] if step < len(intake_counts) else 0)
            elif replay is None:
                elapsed = perf_counter() - started
                limit = cursor
                while limit < len(workload) and workload[limit]["arrival_seconds"] <= elapsed:
                    limit += 1
                if limit == cursor and not engine.has_unfinished_requests():
                    sleep(max(0.0, workload[cursor]["arrival_seconds"] - elapsed))
                    continue
            else:
                if step + 1 not in replay:
                    raise RuntimeError(f"Workload exceeded {len(replay)} replay calls")
                limit = cursor + replay[step + 1]
            arrivals, offsets = [], []
            while cursor < limit:
                row = workload[cursor]
                request_id = str(row["request_id"])
                engine.add_request(
                    request_id, {"prompt_token_ids": list(row["prompt_token_ids"])},
                    sampling_params(n=1, temperature=0, max_tokens=row["output_tokens"],
                                    ignore_eos=True, detokenize=False),
                )
                if collect:
                    arrivals.append(request_id)
                    offsets.append(perf_counter() - started)
                cursor += 1
            step += 1
            if not collect:
                engine.step()
                continue

            before = perf_counter()
            outputs = engine.step()
            duration = perf_counter() - before
            if len(selections) != 1:
                raise RuntimeError(f"Call {step}: expected exactly one scheduler call")
            selected = selections.pop()
            emitted, token_ids, completed = {}, {}, {}
            for output in outputs:
                request_id = output.request_id
                tokens = output.outputs[0].token_ids
                count = len(tokens)
                delta = count - output_counts.get(request_id, 0)
                if delta not in (0, 1):
                    raise RuntimeError(f"Call {step}: unexpected output increment for {request_id}")
                if delta:
                    emitted[request_id] = delta
                    token_ids[request_id] = tokens[-1]
                output_counts[request_id] = count
                if output.finished:
                    completed[request_id] = count
            records.append(dict(step=step, arrivals=arrivals, enqueue_offsets_seconds=offsets,
                                selected=selected, emitted=emitted,
                                emitted_token_ids=token_ids, completed=completed,
                                step_wall_seconds=duration))
        elapsed = perf_counter() - started
    finally:
        if collect:
            scheduler.schedule = original_schedule
    if replay is not None and step != len(replay):
        raise RuntimeError(f"Workload drained after {step} calls, expected {len(replay)}")
    return records, elapsed


def diagnostic_pass(engine, scheduler, model, workload, replay, capture_trace, cuda):
    """Bind the event pair to its engine call before reading any CUDA timings."""
    events = {}
    step = 0
    original_step = engine.step

    def observe_step():
        nonlocal step
        step += 1
        return original_step()

    def before_forward(*_):
        if not step or step in events:
            raise RuntimeError(f"Unexpected additional GPU forward on call {step}")
        start = cuda.Event(enable_timing=True)
        start.record()
        events[step] = (start, None)

    def after_forward(*_):
        start, _ = events[step]
        end = cuda.Event(enable_timing=True)
        end.record()
        events[step] = (start, end)

    pre_hook = model.register_forward_pre_hook(before_forward)
    try:
        post_hook = model.register_forward_hook(after_forward)
        try:
            engine.step = observe_step
            initial, records = capture_trace(engine, scheduler, workload, arrivals_by_call=replay,
                                             replay_steps=len(replay))
            cuda.synchronize()
        finally:
            engine.step = original_step
            post_hook.remove()
    finally:
        pre_hook.remove()
    return initial, records, {step: start.elapsed_time(end) / 1000
                              for step, (start, end) in events.items()}
