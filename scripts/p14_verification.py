"""Independent P14-E verification and non-IID relative analysis."""
import json
from pathlib import Path

from p14_run_state import load_checkpoint
from p14_study import paired_summary
from verify_p7 import digest


def _load_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Required JSON is missing or invalid: {path}") from error


def _verify_gate(run_dir, name, status, count):
    gate = _load_json(Path(run_dir)/name/"gate.json")
    if gate.get("status") != status:
        raise ValueError(f"{name} gate status is not {status}")
    paths, hashes = gate.get("reports"), gate.get("report_sha256")
    if (
        not isinstance(paths, list)
        or not isinstance(hashes, dict)
        or len(paths) != count
        or len(hashes) != count
    ):
        raise ValueError(f"{name} gate has an incomplete report set")
    for path in paths:
        if path not in hashes or digest(path) != hashes[path]:
            raise ValueError(f"{name} report changed: {path}")
        report = _load_json(path)
        if report.get("flash_unchanged") is not True:
            raise ValueError(f"{name} report did not prove unchanged Flash")
    return gate


def verify_run(run_dir):
    run_dir = Path(run_dir).resolve()
    schedule_payload = _load_json(run_dir/"schedule.json")
    schedule = schedule_payload.get("entries")
    if not isinstance(schedule, list):
        raise ValueError("Frozen schedule entries are missing")
    checkpoint = load_checkpoint(run_dir, schedule)
    accepted = checkpoint["accepted"]
    warmup = [record for record in accepted if record["phase"] == "warmup"]
    study = [record for record in accepted if record["phase"] == "study"]
    if len(warmup) != 32 or len(study) != 800 or checkpoint["next"] is not None:
        raise ValueError("A closed 32-warmup + 800-study run is required")
    expected = {
        (item["block"], item["mode"], item["chunk"]) for item in schedule
    }
    if {(row["block"], row["mode"], row["chunk"]) for row in study} != expected:
        raise ValueError("Study reports do not cover the frozen schedule exactly")
    _verify_gate(run_dir, "known-load", "PASS_KNOWN_LOAD_CHECK", 3)
    _verify_gate(run_dir, "pre-zero", "PASS_ZERO_SAMPLES", 5)
    _verify_gate(run_dir, "post-zero", "PASS_ZERO_PAIR", 5)
    latest = _load_json(run_dir/"study"/"latest.json")
    if (
        latest.get("status") != "PASS_P14E_FORMAL_STUDY"
        or latest.get("accepted_count") != 832
        or latest.get("flash_restored_byte_exact") is not True
        or latest.get("recovery_errors")
    ):
        raise ValueError("Formal study did not close with verified Flash recovery")
    result = {
        "status": "PASS_STUDY_VERIFICATION",
        "accepted_warmup": len(warmup),
        "accepted_study": len(study),
        "checkpoint_sha256": checkpoint["chain_sha256"],
        "flash_restored_byte_exact": True,
        "independent_boards": 1,
        "absolute_energy": "NOT_ESTABLISHED",
    }
    return result


def analyze_run(run_dir):
    run_dir = Path(run_dir).resolve()
    verified = verify_run(run_dir)
    schedule_payload = _load_json(run_dir/"schedule.json")
    checkpoint = load_checkpoint(run_dir, schedule_payload["entries"])
    rows = [
        {
            "block": record["block"],
            "mode": record["mode"],
            "chunk": record["chunk"],
            "relative_index_per_call": record["relative_index_per_call"],
        }
        for record in checkpoint["accepted"]
        if record["phase"] == "study"
    ]
    summary = paired_summary(rows)
    observer = [
        record["observer_fraction"] for record in checkpoint["accepted"]
        if record["phase"] == "study"
    ]
    gaps = [
        record["max_midpoint_gap_ms"] for record in checkpoint["accepted"]
        if record["phase"] == "study"
    ]
    holds = [
        record["endpoint_hold_fraction"] for record in checkpoint["accepted"]
        if record["phase"] == "study"
    ]
    return {
        "status": "PASS_STUDY_ANALYSIS",
        "verification": verified,
        "P_B2_percent_by_block": summary["P_vs_B2_percent_by_block"],
        "P_B2_mean_percent": summary["mean_percent"],
        "P_B2_range_percent": summary["range_percent"],
        "independent_boards": summary["independent_boards"],
        "replication": summary["replication"],
        "observer_fraction_range": [min(observer), max(observer)],
        "max_midpoint_gap_ms": max(gaps),
        "endpoint_hold_fraction_range": [min(holds), max(holds)],
        "energy_proxy_only": True,
        "absolute_energy": "NOT_ESTABLISHED",
        "units": (
            "raw_bus_V * offset_corrected_shunt_uV * seconds / call; "
            "instrument-relative, NOT joules"
        ),
    }
