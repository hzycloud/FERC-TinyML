import importlib.util
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT/"scripts/p14_acquisition.py"


_MODULE = None


def acquisition():
    global _MODULE
    if _MODULE is not None:
        return _MODULE
    sys.path.insert(0, str(ROOT/"scripts"))
    spec = importlib.util.spec_from_file_location("p14_acquisition", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _MODULE = module
    return _MODULE


def schedule():
    return [
        {"block": 0, "position": 0, "mode": "B2", "chunk": 0},
        {"block": 0, "position": 1, "mode": "P", "chunk": 0},
        {"block": 1, "position": 0, "mode": "P", "chunk": 1},
    ]


def expected_items(warmup_chunks=2):
    return (
        [
            {"phase": "warmup", "sequence": i, "mode": "full", "block": None, "chunk": i}
            for i in range(warmup_chunks)
        ]
        + [
            {
                "phase": "study",
                "sequence": i,
                "mode": item["mode"],
                "block": item["block"],
                "chunk": item["chunk"],
            }
            for i, item in enumerate(schedule())
        ]
    )


def record_for(item):
    return {
        "phase": item["phase"],
        "sequence": item["sequence"],
        "block": item["block"],
        "mode": item["mode"],
        "chunk": item["chunk"],
        "relative_index_per_call": 2.0,
    }


def advancing(items=None, start_count=0):
    accepted = []
    items = expected_items() if items is None else items

    def advance(record):
        accepted.append(record)
        count = start_count + len(accepted)
        return {
            "accepted_count": count,
            "next": (
                None
                if count == len(items)
                else {"phase": items[count]["phase"], "sequence": items[count]["sequence"]}
            ),
        }

    return advance, accepted


def test_transport_retry_preserves_failures_and_accepts_one_complete_chunk():
    calls = 0
    waits = []

    def capture(phase, item):
        nonlocal calls
        calls += 1
        if calls < 3:
            raise acquisition().TransportCaptureError("dap")
        return record_for(item)

    advance, accepted = advancing(expected_items(warmup_chunks=0)[:1])
    result = acquisition().run_acquisition(
        schedule()[:1],
        capture,
        advance,
        retry_limit=2,
        retry_wait=waits.append,
        warmup_chunks=0,
        start=None,
    )
    assert len(result["failed_attempts"]) == 2
    assert result["accepted_count"] == 1
    assert len(accepted) == 1
    assert waits == [2, 2]


def test_terminal_or_parity_failure_stops_without_retry():
    calls = 0

    def capture(phase, item):
        nonlocal calls
        calls += 1
        raise acquisition().TerminalCaptureError("parity")

    advance, accepted = advancing(expected_items(warmup_chunks=0))
    with pytest.raises(acquisition().TerminalCaptureError):
        acquisition().run_acquisition(
            schedule()[:1], capture, advance, 2, lambda _: None, 0, start=None
        )
    assert calls == 1
    assert accepted == []


def test_all_transport_retries_exhausted_stops_without_advance():
    calls = 0

    def capture(phase, item):
        nonlocal calls
        calls += 1
        raise acquisition().TransportCaptureError("dap")

    advance, accepted = advancing(expected_items(warmup_chunks=0))
    with pytest.raises(acquisition().TransportCaptureError):
        acquisition().run_acquisition(
            schedule()[:1], capture, advance, 2, lambda _: None, 0, start=None
        )
    assert calls == 3
    assert accepted == []


def test_exact_warmup_then_study_order():
    seen = []
    advance, accepted = advancing()

    def capture(phase, item):
        seen.append((phase, item["sequence"], item["mode"], item["chunk"]))
        return record_for(item)

    result = acquisition().run_acquisition(
        schedule(), capture, advance, 2, lambda _: None, 2, start=None
    )
    assert result["accepted_count"] == 5
    assert seen == [
        ("warmup", 0, "full", 0),
        ("warmup", 1, "full", 1),
        ("study", 0, "B2", 0),
        ("study", 1, "P", 0),
        ("study", 2, "P", 1),
    ]


def test_resume_starts_at_checkpoint_without_repeating_accepted_chunks():
    seen = []
    advance, accepted = advancing(start_count=3)

    def capture(phase, item):
        seen.append((phase, item["sequence"]))
        return record_for(item)

    start = {"phase": "study", "sequence": 1, "accepted_count": 3}
    result = acquisition().run_acquisition(
        schedule(), capture, advance, 2, lambda _: None, 2, start=start
    )
    assert result["accepted_count"] == 5
    assert seen == [("study", 1), ("study", 2)]


def test_resume_accepts_the_complete_checkpoint_object():
    seen = []
    advance, accepted = advancing(start_count=3)

    def capture(phase, item):
        seen.append((phase, item["sequence"]))
        return record_for(item)

    checkpoint = {
        "accepted_count": 3,
        "next": {"phase": "study", "sequence": 1},
    }
    result = acquisition().run_acquisition(
        schedule(), capture, advance, 2, lambda _: None, 2, start=checkpoint
    )
    assert result["accepted_count"] == 5
    assert seen == [("study", 1), ("study", 2)]
