"""Bounded P14-E acquisition sequencing with explicit retry semantics."""


class TransportCaptureError(RuntimeError):
    """A pre-validation transport/tool failure may be retried."""


class TerminalCaptureError(RuntimeError):
    """A parity, trace or state failure must stop the study."""


def _expected_items(schedule, warmup_chunks):
    if not isinstance(schedule, list) or not schedule:
        raise ValueError("Nonempty frozen schedule required")
    if type(warmup_chunks) is not int or not 0 <= warmup_chunks <= 10000:
        raise ValueError("Invalid warmup chunk count")
    items = [
        {
            "phase": "warmup",
            "sequence": sequence,
            "block": None,
            "mode": "full",
            "chunk": sequence,
        }
        for sequence in range(warmup_chunks)
    ]
    items.extend(
        {
            "phase": "study",
            "sequence": sequence,
            "block": item["block"],
            "mode": item["mode"],
            "chunk": item["chunk"],
        }
        for sequence, item in enumerate(schedule)
    )
    return items


def _start_index(items, start):
    if start is None:
        return 0, 0
    if not isinstance(start, dict):
        raise ValueError("Checkpoint start must be an object")
    if "next" in start:
        next_ref = start.get("next")
        if next_ref is None:
            phase, sequence = None, None
        elif isinstance(next_ref, dict):
            phase, sequence = next_ref.get("phase"), next_ref.get("sequence")
        else:
            raise ValueError("Checkpoint next reference is invalid")
    else:
        phase, sequence = start.get("phase"), start.get("sequence")
    accepted = start.get("accepted_count")
    if type(accepted) is not int or accepted < 0:
        raise ValueError("Checkpoint accepted count is invalid")
    if phase is None and sequence is None:
        if accepted != len(items):
            raise ValueError("Complete checkpoint has the wrong accepted count")
        return len(items), accepted
    for index, item in enumerate(items):
        if item["phase"] == phase and item["sequence"] == sequence:
            if accepted != index:
                raise ValueError("Checkpoint next tuple and accepted count disagree")
            return index, accepted
    raise ValueError("Checkpoint next tuple is outside the frozen acquisition")


def _record_matches(record, item):
    return (
        isinstance(record, dict)
        and all(record.get(key) == item[key] for key in
                ("phase", "sequence", "block", "mode", "chunk"))
    )


def run_acquisition(
    schedule,
    capture,
    advance,
    retry_limit,
    retry_wait,
    warmup_chunks,
    start=None,
):
    if type(retry_limit) is not int or not 0 <= retry_limit <= 10:
        raise ValueError("Retry limit is outside the bounded range")
    items = _expected_items(schedule, warmup_chunks)
    index, accepted_count = _start_index(items, start)
    failed_attempts = []
    first_attempted = items[index] if index < len(items) else None
    while index < len(items):
        item = items[index]
        record = None
        for attempt in range(1, retry_limit+2):
            try:
                record = capture(item["phase"], dict(item))
                break
            except TransportCaptureError as error:
                failed_attempts.append(
                    {
                        "phase": item["phase"],
                        "sequence": item["sequence"],
                        "attempt": attempt,
                        "kind": "transport",
                        "error": str(error),
                    }
                )
                if attempt == retry_limit+1:
                    raise
                retry_wait(2)
            except TerminalCaptureError as error:
                failed_attempts.append(
                    {
                        "phase": item["phase"],
                        "sequence": item["sequence"],
                        "attempt": attempt,
                        "kind": "terminal",
                        "error": str(error),
                    }
                )
                raise
        if not _record_matches(record, item):
            raise TerminalCaptureError("Capture record differs from scheduled item")
        checkpoint = advance(record)
        accepted_count += 1
        if (
            not isinstance(checkpoint, dict)
            or checkpoint.get("accepted_count") != accepted_count
        ):
            raise TerminalCaptureError("Checkpoint did not accept exactly one item")
        index += 1
        next_item = items[index] if index < len(items) else None
        expected_next = (
            None
            if next_item is None
            else {"phase": next_item["phase"], "sequence": next_item["sequence"]}
        )
        if checkpoint.get("next") != expected_next:
            raise TerminalCaptureError("Checkpoint next item differs from frozen schedule")
    return {
        "status": "PASS_ACQUISITION",
        "accepted_count": accepted_count,
        "attempted_count": len(items)-_start_index(items, start)[0],
        "failed_attempts": failed_attempts,
        "first_attempted": first_attempted,
        "absolute_energy": "NOT_ESTABLISHED",
    }
