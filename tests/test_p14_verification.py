import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT/"scripts/p14_verification.py"


def verification():
    sys.path.insert(0, str(ROOT/"scripts"))
    spec = importlib.util.spec_from_file_location("p14_verification", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_state():
    from p14_run_state import canonical_sha256, create_run, INITIAL_CHAIN
    return canonical_sha256, create_run, INITIAL_CHAIN


def schedule():
    from p14_study import measurement_schedule
    return measurement_schedule(142)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2)+"\n")


def make_gate(run_dir, name, status, count):
    paths = []
    hashes = {}
    for index in range(count):
        path = run_dir/name/f"probe-{index+1:02d}.json"
        write_json(path, {"flash_unchanged": True, "index": index})
        paths.append(str(path))
        hashes[str(path)] = sha(path)
    gate = {"status": status, "reports": paths, "report_sha256": hashes}
    write_json(run_dir/name/"gate.json", gate)
    return gate


def complete_run(tmp_path):
    run_dir = tmp_path/"complete"
    sys.path.insert(0, str(ROOT/"scripts"))
    canonical_sha256, create_run, initial_chain = run_state()
    entries = schedule()
    metadata = {
        "warmup_chunks": 32,
        "study_chunks": 800,
        "absolute_energy": "NOT_ESTABLISHED",
    }
    create_run(run_dir, metadata, entries)
    write_json(run_dir/"schedule.json", {"entries": entries})
    accepted = []
    for sequence in range(32):
        path = run_dir/"chunk-reports"/f"warmup-{sequence:03d}.json"
        write_json(path, {"phase": "warmup", "sequence": sequence})
        accepted.append(
            {
                "phase": "warmup",
                "sequence": sequence,
                "block": None,
                "mode": "full",
                "chunk": sequence,
                "report": str(path),
                "report_sha256": sha(path),
                "relative_index_per_call": 1.0,
                "observer_fraction": 0.02,
                "endpoint_hold_fraction": 0.001,
                "max_midpoint_gap_ms": 75,
            }
        )
    for sequence, item in enumerate(entries):
        path = run_dir/"chunk-reports"/f"study-{sequence:03d}.json"
        write_json(path, {"phase": "study", "sequence": sequence})
        accepted.append(
            {
                "phase": "study",
                "sequence": sequence,
                "block": item["block"],
                "mode": item["mode"],
                "chunk": item["chunk"],
                "report": str(path),
                "report_sha256": sha(path),
                "relative_index_per_call": 2.0 if item["mode"] == "P" else 1.0,
                "observer_fraction": 0.02,
                "endpoint_hold_fraction": 0.001,
                "max_midpoint_gap_ms": 75,
            }
        )
    chain = initial_chain
    for record in accepted:
        chain = hashlib.sha256(
            (chain+canonical_sha256(record)).encode()
        ).hexdigest()
    write_json(
        run_dir/"checkpoint.json",
        {
            "format": "P14E_CHECKPOINT_V1",
            "accepted": accepted,
            "accepted_count": 832,
            "chain_sha256": chain,
            "next": None,
        },
    )
    make_gate(run_dir, "known-load", "PASS_KNOWN_LOAD_CHECK", 3)
    make_gate(run_dir, "pre-zero", "PASS_ZERO_SAMPLES", 5)
    make_gate(run_dir, "post-zero", "PASS_ZERO_PAIR", 5)
    write_json(
        run_dir/"study/latest.json",
        {
            "status": "PASS_P14E_FORMAL_STUDY",
            "accepted_count": 832,
            "flash_restored_byte_exact": True,
            "recovery_errors": [],
            "absolute_energy": "NOT_ESTABLISHED",
        },
    )
    return run_dir


def damage_run(run_dir, fault):
    checkpoint_path = run_dir/"checkpoint.json"
    checkpoint = json.loads(checkpoint_path.read_text())
    if fault == "missing":
        Path(checkpoint["accepted"][0]["report"]).unlink()
    if fault == "duplicate":
        checkpoint["accepted"].append(checkpoint["accepted"][-1])
        checkpoint["accepted_count"] = len(checkpoint["accepted"])
        write_json(checkpoint_path, checkpoint)
    if fault == "tamper":
        Path(checkpoint["accepted"][0]["report"]).write_text("{}")
    if fault == "drift":
        gate = json.loads((run_dir/"post-zero/gate.json").read_text())
        gate["status"] = "FAIL_ZERO_PAIR"
        write_json(run_dir/"post-zero/gate.json", gate)


def test_verify_requires_all_warmup_study_zero_and_recovery_evidence(tmp_path):
    run_dir = complete_run(tmp_path)
    result = verification().verify_run(run_dir)
    assert result["status"] == "PASS_STUDY_VERIFICATION"
    assert result["accepted_warmup"] == 32
    assert result["accepted_study"] == 800
    assert result["flash_restored_byte_exact"] is True


@pytest.mark.parametrize("fault", ["missing", "duplicate", "tamper", "drift"])
def test_verify_rejects_incomplete_or_tampered_run(tmp_path, fault):
    run_dir = complete_run(tmp_path)
    damage_run(run_dir, fault)
    with pytest.raises(ValueError):
        verification().verify_run(run_dir)


def test_analysis_is_complete_block_paired_and_not_joules(tmp_path):
    run_dir = complete_run(tmp_path)
    verification().verify_run(run_dir)
    result = verification().analyze_run(run_dir)
    assert result["P_B2_percent_by_block"] == [100.0]*5
    assert result["independent_boards"] == 1
    assert result["energy_proxy_only"] is True
    assert result["absolute_energy"] == "NOT_ESTABLISHED"
    assert "joule" in result["units"].lower()
