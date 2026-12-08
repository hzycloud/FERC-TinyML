import importlib.util
import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT/"scripts/p14_run_state.py"


def state():
    sys.path.insert(0, str(ROOT/"scripts"))
    spec = importlib.util.spec_from_file_location("p14_run_state", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def schedule():
    return [
        {"block": 0, "position": 0, "mode": "B2", "chunk": 0},
        {"block": 0, "position": 1, "mode": "P", "chunk": 0},
        {"block": 1, "position": 0, "mode": "P", "chunk": 1},
    ]


def metadata():
    return {"run_id": "unit-run", "warmup_chunks": 2}


def record(tmp_path, index):
    report = tmp_path/f"record-{index}.json"
    report.write_text(json.dumps({"index": index}))
    return {
        "phase": "warmup" if index < 2 else "study",
        "sequence": index if index < 2 else index - 2,
        "block": None if index < 2 else schedule()[index - 2]["block"],
        "mode": "full" if index < 2 else schedule()[index - 2]["mode"],
        "chunk": index if index < 2 else schedule()[index - 2]["chunk"],
        "report": str(report),
        "report_sha256": state().canonical_sha256({"index": index}),
        "relative_index_per_call": 1.25,
    }


def prepared(tmp_path, accepted=0):
    run_dir = tmp_path/"run"
    state().create_run(run_dir, metadata(), schedule())
    for index in range(accepted):
        row = record(tmp_path, index)
        row["report_sha256"] = __import__("hashlib").sha256(
            Path(row["report"]).read_bytes()
        ).hexdigest()
        state().advance_checkpoint(run_dir, row, schedule())
    return run_dir


def test_run_directory_binds_metadata_and_schedule(tmp_path):
    run_dir = prepared(tmp_path)
    identity = json.loads((run_dir/"run.json").read_text())
    checkpoint = state().load_checkpoint(run_dir, schedule())
    assert identity["metadata"] == metadata()
    assert identity["schedule_sha256"] == state().canonical_sha256(schedule())
    assert checkpoint["next"] == {"phase": "warmup", "sequence": 0}
    assert checkpoint["accepted"] == []


def test_checkpoint_advances_one_exact_schedule_item(tmp_path):
    run_dir = prepared(tmp_path)
    row = record(tmp_path, 0)
    row["report_sha256"] = __import__("hashlib").sha256(
        Path(row["report"]).read_bytes()
    ).hexdigest()
    checkpoint = state().advance_checkpoint(run_dir, row, schedule())
    assert checkpoint["next"] == {"phase": "warmup", "sequence": 1}
    assert checkpoint["accepted_count"] == 1
    assert state().load_checkpoint(run_dir, schedule()) == checkpoint


@pytest.mark.parametrize("fault", ["gap", "duplicate", "tamper", "partial"])
def test_checkpoint_rejects_non_prefix_state(tmp_path, fault):
    run_dir = prepared(tmp_path, accepted=2)
    path = run_dir/"checkpoint.json"
    value = json.loads(path.read_text())
    if fault == "gap":
        del value["accepted"][0]
        value["accepted_count"] = len(value["accepted"])
    if fault == "duplicate":
        value["accepted"].append(value["accepted"][-1])
        value["accepted_count"] = len(value["accepted"])
    if fault == "tamper":
        value["accepted"][0]["relative_index_per_call"] = 99
    if fault == "partial":
        path.write_text(json.dumps(value)[:20])
    else:
        path.write_text(json.dumps(value))
    with pytest.raises(ValueError):
        state().load_checkpoint(run_dir, schedule())


def test_checkpoint_accepts_an_ignored_temporary_write(tmp_path):
    run_dir = prepared(tmp_path, accepted=1)
    (run_dir/"checkpoint.json.tmp").write_text('{"partial":')
    checkpoint = state().load_checkpoint(run_dir, schedule())
    assert checkpoint["accepted_count"] == 1


def test_wrong_report_hash_cannot_advance(tmp_path):
    run_dir = prepared(tmp_path)
    row = record(tmp_path, 0)
    row["report_sha256"] = "0"*64
    with pytest.raises(ValueError):
        state().advance_checkpoint(run_dir, row, schedule())
