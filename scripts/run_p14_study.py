"""Prepare P14-E inputs; --run-check performs ONLY five eight-input diagnostics."""
import argparse
import csv
import datetime
import json
import hashlib
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import time

from ina226_probe import openocd_base, tcl_path
from p14_protocol import MODES, MAILBOX_BYTES, fnv1a, validate_armed, decode_capture
from p14_study import (
    select_inputs,
    measurement_schedule,
    validate_decisions,
    validate_build_identity,
    relative_integral,
)
from p14_evidence import (
    load_study_config,
    summarize_known_load,
    summarize_zero,
    validate_zero_pair,
    validate_zero_summary,
)
from p14_run_state import advance_checkpoint, create_run, load_checkpoint
from p14_acquisition import (
    TerminalCaptureError,
    TransportCaptureError,
    run_acquisition,
)
from p14_verification import analyze_run, verify_run
from run_p14_energy import measurement_command, recover_flash, P13_BIN, P13_SHA
from verify_p7 import digest

ROOT = Path(__file__).resolve().parents[1]


def _utc_stamp():
    return datetime.datetime.now(datetime.timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )


def _atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name+".tmp")
    temporary.write_text(json.dumps(value, indent=2)+"\n", encoding="utf-8", newline="\n")
    temporary.replace(path)


def _run_logged(command, log_path, timeout=60):
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("wb") as stream:
        process = subprocess.run(
            list(map(str, command)),
            cwd=ROOT,
            stdout=stream,
            stderr=subprocess.STDOUT,
            timeout=timeout,
        )
    entry = {
        "command": list(map(str, command)),
        "log": str(log_path),
        "exit_code": process.returncode,
        "log_sha256": digest(log_path),
    }
    return entry


def _verify_study_assets(build_report):
    build = json.loads(Path(build_report).read_text(encoding="utf-8"))
    if build["status"] != "PASS_P14D_SOFTWARE_BUILD":
        raise ValueError("Build must pass first")
    validate_build_identity(build, digest(build_report))
    for group in ("input_sha256", "artifacts"):
        for path, expected in build[group].items():
            if digest(path) != expected:
                raise ValueError("Changed build input/artifact: "+path)
    provenance_path = ROOT/"reports/selected_replay.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    sealed_path = ROOT/"reports/p13/delivery_manifest.json"
    sealed_sha = "84355473901184dc9834756f0d9caaed7f6e268ca2e05ae4d98c8897b4c42ce6"
    if digest(sealed_path) != sealed_sha:
        raise ValueError("Sealed P13 manifest changed")
    frozen_path = ROOT/"results/p13/parity/host_q15_decisions.csv"
    sealed = json.loads(sealed_path.read_text(encoding="utf-8"))
    if digest(frozen_path) != sealed["artifacts"]["results/p13/parity/host_q15_decisions.csv"]:
        raise ValueError("Frozen P13 reference changed")
    source = ROOT/"results/selected-replay/inputs.u8"
    roster_path = ROOT/"results/selected-replay/windows.csv"
    for path in (source, roster_path):
        key = str(path.relative_to(ROOT)).replace("/", "\\")
        if digest(path) != provenance["artifacts"][key]:
            raise ValueError("Canonical replay source changed")
    with roster_path.open(newline="") as stream:
        roster = list(csv.DictReader(stream))
    selected, ids = select_inputs(source.read_bytes(), roster)
    with frozen_path.open(newline="") as stream:
        frozen = {
            (int(row["row"]), row["mode"]): {
                key: int(value) for key, value in row.items() if key not in ("row", "mode")
            }
            for row in csv.DictReader(stream)
            if int(row["row"]) < 256
        }
    return build, provenance_path, sealed_path, source, roster_path, frozen_path, selected, ids, frozen


def prepare_study_run(run_dir, build_report):
    run_dir = Path(run_dir).resolve()
    if run_dir.exists():
        raise ValueError("Run directory already exists; preparation never overwrites")
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    config_path = ROOT/"configs/p14_study.json"
    config = load_study_config(config_path)
    assets = _verify_study_assets(build_report)
    build, provenance_path, sealed_path, source, roster_path, frozen_path, selected, ids, frozen = assets
    schedule = measurement_schedule(config["seed"])
    metadata = {
        "run_id": run_dir.name,
        "warmup_chunks": config["warmup_chunks"],
        "study_chunks": config["study_chunks"],
        "seed": config["seed"],
        "protocol": config["protocol"],
        "config_sha256": digest(config_path),
        "build_report_sha256": digest(build_report),
        "p13_manifest_sha256": digest(sealed_path),
        "input_sha256": digest_bytes(selected),
        "hardware": "NOT_TOUCHED",
        "absolute_energy": "NOT_ESTABLISHED",
    }
    staging = run_dir.with_name(run_dir.name+".staging-"+_utc_stamp())
    create_run(staging, metadata, schedule)
    try:
        binary = staging/"inputs-256.u8"
        binary.write_bytes(selected)
        (staging/"input-ids.json").write_text(
            json.dumps(ids, indent=2)+"\n", encoding="utf-8", newline="\n"
        )
        plan = {
            "entries": schedule,
            "input_rows": list(range(256)),
            "input_sha256": digest(binary),
            "selection": "Frozen numeric row IDs 0..255; labels ignored",
            "seed": config["seed"],
            "modes": list(MODES),
            "chunks": 32,
            "inputs_per_chunk": 8,
            "target_ms": config["target_ms"],
            "warmup_chunks": config["warmup_chunks"],
            "study_chunks": config["study_chunks"],
            "absolute_energy": "NOT_ESTABLISHED",
        }
        _atomic_json(staging/"schedule.json", plan)
        with tempfile.TemporaryDirectory(dir=run_dir.parent) as temporary:
            temporary = Path(temporary)
            reference = temporary/"host-decisions.csv"
            command = [build["host_reference"], binary, reference, "256"]
            command_log = _run_logged(command, temporary/"host-reference.log", timeout=120)
            if command_log["exit_code"]:
                raise RuntimeError(
                    (temporary/"host-reference.log").read_text(errors="replace")
                )
            with reference.open(newline="") as stream:
                refs = {
                    (int(row["row"]), row["mode"]): {
                        key: int(value)
                        for key, value in row.items()
                        if key not in ("row", "mode")
                    }
                    for row in csv.DictReader(stream)
                }
            if len(refs) != 1280 or refs != frozen or any(row["status"] for row in refs.values()):
                raise ValueError("256 x 5 Host-C decisions differ from frozen P13")
            shutil.copy2(reference, staging/"host-decisions.csv")
            shutil.copy2(temporary/"host-reference.log", staging/"host-reference.log")
        preparation = {
            "status": "PASS_P14E_STUDY_PREPARATION",
            "run_id": run_dir.name,
            "source_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            "working_tree_dirty": bool(
                subprocess.check_output(
                    ["git", "status", "--porcelain"], cwd=ROOT, text=True
                ).strip()
            ),
            "host_decisions_verified": 1280,
            "input_sha256": digest(binary),
            "schedule_sha256": digest(staging/"schedule.json"),
            "config_sha256": metadata["config_sha256"],
            "build_report_sha256": metadata["build_report_sha256"],
            "p13_manifest_sha256": metadata["p13_manifest_sha256"],
            "command": command_log,
            "hardware": "NOT_TOUCHED",
            "absolute_energy": "NOT_ESTABLISHED",
        }
        _atomic_json(staging/"preparation.json", preparation)
        staging.replace(run_dir)
    except BaseException as error:
        _atomic_json(
            staging/"failure.json",
            {"status": "FAIL_P14E_STUDY_PREPARATION",
             "error": f"{type(error).__name__}: {error}"},
        )
        raise
    print(json.dumps({"status": preparation["status"], "run_dir": str(run_dir)}))
    return 0


def digest_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _load_run_schedule(run_dir):
    run_dir = Path(run_dir)
    try:
        plan = json.loads((run_dir/"schedule.json").read_text(encoding="utf-8"))
        schedule = plan["entries"]
    except (OSError, KeyError, json.JSONDecodeError) as error:
        raise ValueError("run.json or schedule.json is missing or invalid") from error
    load_checkpoint(run_dir, schedule)
    return schedule, plan


def _probe_repetitions(run_dir, stage_name, count):
    run_dir = Path(run_dir)
    stage_root = run_dir/stage_name
    attempt = stage_root/("attempt-"+_utc_stamp())
    attempt.mkdir(parents=True, exist_ok=False)
    commands, reports = [], []
    try:
        for index in range(1, count+1):
            output = attempt/f"probe-{index:02}.json"
            command = [
                sys.executable,
                ROOT/"scripts/ina226_probe.py",
                "--run",
                "--analog-check",
                "--swd-only",
                "--output",
                output,
            ]
            commands.append(
                _run_logged(command, attempt/f"probe-{index:02}.log", timeout=60)
            )
            if commands[-1]["exit_code"]:
                raise RuntimeError(
                    (attempt/f"probe-{index:02}.log").read_text(errors="replace")
                )
            report = json.loads(output.read_text(encoding="utf-8"))
            if report.get("status") != "CAPTURED_INA226_RAW":
                raise ValueError(f"Probe repetition {index} did not capture analog data")
            reports.append(report)
    except BaseException as error:
        _atomic_json(
            attempt/"failure.json",
            {"status": f"FAIL_{stage_name.upper()}", "error": f"{type(error).__name__}: {error}",
             "commands": commands},
        )
        raise
    return attempt, reports, commands


def _read_stage_gate(run_dir, stage):
    path = Path(run_dir)/stage/"gate.json"
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{stage} gate is invalid") from error


def run_known_load_stage(run_dir, build_report, load_id, dmm_current_ma):
    run_dir = Path(run_dir).resolve()
    schedule, plan = _load_run_schedule(run_dir)
    if _read_stage_gate(run_dir, "known-load") is not None:
        raise ValueError("Known-load gate already exists for this run")
    config_path = ROOT/"configs/p14_study.json"
    config = load_study_config(config_path)
    attempt, reports, commands = _probe_repetitions(
        run_dir, "known-load", config["known_load_repetitions"]
    )
    try:
        summary = summarize_known_load(reports, dmm_current_ma, config)
        gate = {
            **summary,
            "run_id": run_dir.name,
            "load_id": load_id,
            "attempt": str(attempt),
            "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "reports": [str(path) for path in sorted(attempt.glob("probe-*.json"))],
            "report_sha256": {
                str(path): digest(path) for path in sorted(attempt.glob("probe-*.json"))
            },
            "commands": commands,
            "config_sha256": digest(config_path),
        }
    except Exception as error:
        _atomic_json(
            attempt/"failure.json",
            {
                "status": "FAIL_KNOWN_LOAD_GATE",
                "error": f"{type(error).__name__}: {error}",
                "commands": commands,
            },
        )
        raise
    _atomic_json(attempt/"summary.json", gate)
    _atomic_json(run_dir/"known-load/gate.json", gate)
    print(json.dumps({"status": gate["status"], "attempt": str(attempt)}))
    return 0


def run_zero_stage(run_dir, phase):
    run_dir = Path(run_dir).resolve()
    schedule, plan = _load_run_schedule(run_dir)
    config = load_study_config(ROOT/"configs/p14_study.json")
    if _read_stage_gate(run_dir, phase+"-zero") is not None:
        raise ValueError(f"{phase}-zero gate already exists for this run")
    if phase == "pre":
        known = _read_stage_gate(run_dir, "known-load")
        if known is None or known.get("status") != "PASS_KNOWN_LOAD_CHECK":
            raise ValueError("A passing known-load check is required before pre-zero")
    if phase == "post":
        checkpoint = load_checkpoint(run_dir, schedule)
        expected = config["warmup_chunks"]+config["study_chunks"]
        if checkpoint["accepted_count"] != expected or checkpoint["next"] is not None:
            raise ValueError(
                f"Post-zero requires all {config['study_chunks']} study chunks and "
                f"{config['warmup_chunks']} warmup chunks"
            )
    attempt, reports, commands = _probe_repetitions(
        run_dir, phase+"-zero", 5
    )
    try:
        summary = summarize_zero(reports, config, phase)
        if phase == "pre":
            validation = validate_zero_summary(summary, config)
            gate = {
                **validation,
                "summary": summary,
                "run_id": run_dir.name,
                "attempt": str(attempt),
                "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "reports": [str(path) for path in sorted(attempt.glob("probe-*.json"))],
                "report_sha256": {
                    str(path): digest(path) for path in sorted(attempt.glob("probe-*.json"))
                },
                "commands": commands,
                "config_sha256": digest(ROOT/"configs/p14_study.json"),
            }
        else:
            pre = _read_stage_gate(run_dir, "pre-zero")
            if pre is None or pre.get("status") != "PASS_ZERO_SAMPLES":
                raise ValueError("A passing pre-zero gate is required before post-zero")
            pair = validate_zero_pair(pre["summary"], summary, config)
            gate = {
                **pair,
                "summary": summary,
                "run_id": run_dir.name,
                "attempt": str(attempt),
                "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "reports": [str(path) for path in sorted(attempt.glob("probe-*.json"))],
                "report_sha256": {
                    str(path): digest(path) for path in sorted(attempt.glob("probe-*.json"))
                },
                "commands": commands,
                "config_sha256": digest(ROOT/"configs/p14_study.json"),
            }
    except Exception as error:
        _atomic_json(
            attempt/"failure.json",
            {
                "status": f"FAIL_{phase.upper()}_ZERO_GATE",
                "error": f"{type(error).__name__}: {error}",
                "commands": commands,
            },
        )
        raise
    _atomic_json(attempt/"summary.json", gate)
    _atomic_json(run_dir/(phase+"-zero")/"gate.json", gate)
    print(json.dumps({"status": gate["status"], "attempt": str(attempt)}))
    return 0


def _validate_gate_report_hashes(gate, label, required_count):
    reports = gate.get("report_sha256")
    paths = gate.get("reports")
    if (
        not isinstance(reports, dict)
        or not isinstance(paths, list)
        or len(paths) != required_count
        or len(reports) != required_count
    ):
        raise ValueError(f"{label} does not contain {required_count} report hashes")
    for path in paths:
        if path not in reports or digest(path) != reports[path]:
            raise ValueError(f"{label} report content changed: {path}")


def run_study_stage(run_dir, build_report):
    run_dir = Path(run_dir).resolve()
    config_path = ROOT/"configs/p14_study.json"
    config = load_study_config(config_path)
    schedule, plan = _load_run_schedule(run_dir)
    build, provenance_path, sealed_path, source, roster_path, frozen_path, selected, ids, frozen = (
        _verify_study_assets(build_report)
    )
    identity = json.loads((run_dir/"run.json").read_text(encoding="utf-8"))
    metadata = identity["metadata"]
    if (
        metadata.get("build_report_sha256") != digest(build_report)
        or metadata.get("config_sha256") != digest(config_path)
        or metadata.get("p13_manifest_sha256") != digest(sealed_path)
        or metadata.get("input_sha256") != digest(run_dir/"inputs-256.u8")
    ):
        raise ValueError("Prepared run identity differs from sealed build or config")
    with (run_dir/"host-decisions.csv").open(newline="") as stream:
        prepared_refs = {
            (int(row["row"]), row["mode"]): {
                key: int(value)
                for key, value in row.items()
                if key not in ("row", "mode")
            }
            for row in csv.DictReader(stream)
        }
    if len(prepared_refs) != 1280 or prepared_refs != frozen:
        raise ValueError("Prepared Host-C decisions differ from sealed P13")
    known = _read_stage_gate(run_dir, "known-load")
    pre = _read_stage_gate(run_dir, "pre-zero")
    if known is None or known.get("status") != "PASS_KNOWN_LOAD_CHECK":
        raise ValueError("A passing known-load gate is required before formal study")
    if pre is None or pre.get("status") != "PASS_ZERO_SAMPLES":
        raise ValueError("A passing pre-zero gate is required before formal study")
    _validate_gate_report_hashes(known, "known-load gate", config["known_load_repetitions"])
    _validate_gate_report_hashes(pre, "pre-zero gate", 5)
    try:
        created = datetime.datetime.fromisoformat(pre["created_utc"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Pre-zero gate has no valid creation time") from error
    if created.tzinfo is None:
        raise ValueError("Pre-zero gate creation time has no timezone")
    age = datetime.datetime.now(datetime.timezone.utc)-created
    if age.total_seconds() < 0 or age > datetime.timedelta(hours=config["pre_zero_max_age_hours"]):
        raise ValueError("Pre-zero gate is not fresh for the formal study")
    start = load_checkpoint(run_dir, schedule)
    selected = (run_dir/"inputs-256.u8").read_bytes()
    if digest_bytes(selected) != metadata["input_sha256"]:
        raise ValueError("Prepared input bytes changed")
    attempt = run_dir/"study"/("attempt-"+_utc_stamp())
    attempt.mkdir(parents=True, exist_ok=False)
    before, after = attempt/"flash-before.bin", attempt/"flash-restored.bin"
    report = {
        "status": "P14E_FORMAL_STUDY_RUNNING",
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "working_tree_dirty": bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=ROOT, text=True
            ).strip()
        ),
        "run_id": run_dir.name,
        "attempt": str(attempt),
        "commands": [],
        "captures": [],
        "failed_attempts": [],
        "warmup_chunks": config["warmup_chunks"],
        "study_chunks": config["study_chunks"],
        "absolute_energy": "NOT_ESTABLISHED",
    }
    base, touched, programmed = None, False, False
    code = 1

    def run(command, label, timeout=60):
        log = attempt/(label+".log")
        entry = _run_logged(command, log, timeout=timeout)
        report["commands"].append(entry)
        if entry["exit_code"]:
            raise RuntimeError(f"{label}: {log.read_text(errors='replace')}")
        return entry

    capture_number = 0

    def capture_chunk(phase, item):
        nonlocal capture_number
        capture_number += 1
        subdir = attempt/f"capture-{capture_number:04d}-{phase}-{item['sequence']:03d}"
        subdir.mkdir(parents=False, exist_ok=False)
        chunk = item["chunk"]
        data = selected[chunk*8*1152:(chunk+1)*8*1152]
        if len(data) != 8*1152:
            raise TerminalCaptureError("Frozen input chunk is incomplete")
        mode = MODES.index(item["mode"])
        params = subdir/"params.bin"
        readback = subdir/"input-readback.bin"
        armed = subdir/"armed-header.bin"
        raw = subdir/"capture.bin"
        source = subdir/"inputs.u8"
        source.write_bytes(data)
        params.write_bytes(struct.pack("<4I", mode, 8, config["target_ms"], fnv1a(data)))
        try:
            run(
                [
                    *base,
                    "-c",
                    f"init; halt; mww {build['mailbox_address']+12:#x} 0; "
                    f"load_image {tcl_path(source)} {build['mailbox_address']+128:#x}; "
                    f"load_image {tcl_path(params)} {build['mailbox_address']+16:#x}; "
                    f"mww {build['mailbox_address']+8:#x} 0; "
                    f"dump_image {tcl_path(readback)} {build['mailbox_address']+128:#x} {len(data)}; "
                    f"dump_image {tcl_path(armed)} {build['mailbox_address']:#x} 32; shutdown",
                ],
                f"{subdir.name}-upload",
            )
        except Exception as error:
            _atomic_json(
                subdir/"failure.json",
                {"kind": "transport", "error": f"{type(error).__name__}: {error}"},
            )
            raise TransportCaptureError(str(error)) from error
        if readback.read_bytes() != data:
            raise TerminalCaptureError("Input SWD readback mismatch")
        try:
            validate_armed(armed.read_bytes(), mode, 8, config["target_ms"], fnv1a(data))
        except Exception as error:
            raise TerminalCaptureError(f"Armed request mismatch: {error}") from error
        try:
            run([*base, "-c", measurement_command(build["mailbox_address"], raw)], subdir.name+"-run")
            result = decode_capture(raw.read_bytes())
        except Exception as error:
            _atomic_json(
                subdir/"failure.json",
                {"kind": "transport", "error": f"{type(error).__name__}: {error}"},
            )
            raise TransportCaptureError(str(error)) from error
        try:
            if raw.read_bytes()[128:128+len(data)] != data:
                raise ValueError("Captured inputs changed")
            references = [
                prepared_refs[(chunk*8+offset, item["mode"])]
                for offset in range(8)
            ]
            validate_decisions(
                result, data, references, mode, config["target_ms"]
            )
            integral = relative_integral(result, pre["summary"]["pooled_shunt_mean_uv"])
        except Exception as error:
            _atomic_json(
                subdir/"failure.json",
                {"kind": "terminal", "error": f"{type(error).__name__}: {error}"},
            )
            raise TerminalCaptureError(str(error)) from error
        chunk_report = {
            "phase": phase,
            "sequence": item["sequence"],
            "block": item["block"],
            "mode": item["mode"],
            "chunk": chunk,
            "inputs": [chunk*8+offset for offset in range(8)],
            "raw": str(raw),
            "raw_sha256": digest(raw),
            "params_sha256": digest(params),
            "readback_sha256": digest(readback),
            "decision_parity": "PASS",
            **result,
            **integral,
        }
        path = subdir/"chunk.json"
        _atomic_json(path, chunk_report)
        return {
            "phase": phase,
            "sequence": item["sequence"],
            "block": item["block"],
            "mode": item["mode"],
            "chunk": chunk,
            "report": str(path),
            "report_sha256": digest(path),
            "relative_index_per_call": integral["relative_index_per_call"],
            "observer_fraction": integral["observer_fraction"],
            "endpoint_hold_fraction": integral["endpoint_hold_fraction"],
            "max_midpoint_gap_ms": integral["max_midpoint_gap_ms"],
        }

    def advance(record):
        checkpoint = advance_checkpoint(run_dir, record, schedule)
        report["captures"].append(record)
        return checkpoint

    try:
        address = build["mailbox_address"]
        if not 0x20000000 <= address < address+MAILBOX_BYTES <= 0x20004800:
            raise ValueError("Unsafe mailbox range")
        if digest(P13_BIN) != P13_SHA:
            raise ValueError("Frozen P13 restoration image changed")
        base = [
            part.replace("-work-area-size 0", "-work-area-size 4096")
            for part in openocd_base(report)
        ]
        touched = True
        run(
            [
                *base,
                "-c",
                f"init; reset halt; echo [format {{P14_DEV_ID=0x%08x}} "
                f"[mrw 0xE0042000]]; dump_image {tcl_path(before)} 0x08000000 65536; shutdown",
            ],
            "backup-original-flash",
        )
        if (
            before.stat().st_size != 65536
            or before.read_bytes()[:P13_BIN.stat().st_size] != P13_BIN.read_bytes()
            or "P14_DEV_ID=0x20036410"
            not in (attempt/"backup-original-flash.log").read_text(errors="replace")
        ):
            raise ValueError("Device identity or frozen P13 image mismatch")
        programmed = True
        run(
            [
                *base,
                "-c",
                f"program {tcl_path(Path(build['firmware_elf']))} verify reset exit",
            ],
            "program-measurement-image",
        )
        acquired = run_acquisition(
            schedule,
            capture_chunk,
            advance,
            retry_limit=config["retry_limit"],
            retry_wait=time.sleep,
            warmup_chunks=config["warmup_chunks"],
            start=start,
        )
        report.update(acquired)
        report["status"] = "PASS_P14E_FORMAL_STUDY"
        code = 0
    except BaseException as error:
        report.update(
            status="FAIL_P14E_FORMAL_STUDY",
            error=f"{type(error).__name__}: {error}",
        )
        code = 130 if isinstance(error, KeyboardInterrupt) else 1
    finally:
        if touched:
            recovery = recover_flash(run, base, before, after, programmed)
            report.update(recovery)
            if recovery.get("recovery_errors"):
                report["status"] = "FAIL_RECOVERY_REQUIRES_OPERATOR"
                code = 1
        report["exit_code"] = code
        report["artifacts"] = {
            str(path): digest(path)
            for path in attempt.rglob("*")
            if path.is_file() and path.name != "report.json"
        }
        _atomic_json(attempt/"report.json", report)
        _atomic_json(run_dir/"study/latest.json", report)
    print(
        json.dumps(
            {
                "status": report["status"],
                "error": report.get("error"),
                "accepted_count": report.get("accepted_count"),
                "exit_code": code,
            },
            indent=2,
        )
    )
    return code


def run_verify_stage(run_dir):
    run_dir = Path(run_dir).resolve()
    result = verify_run(run_dir)
    _atomic_json(run_dir/"verification.json", result)
    print(json.dumps(result, indent=2))
    return 0


def run_analyze_stage(run_dir):
    run_dir = Path(run_dir).resolve()
    result = analyze_run(run_dir)
    _atomic_json(run_dir/"analysis.json", result)
    print(json.dumps(result, indent=2))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument('--run-check', action='store_true', help='program/restore, first 8 inputs only; NOT formal study')
    actions.add_argument('--prepare-study', type=Path, metavar='RUN_DIR',
                         help='preparation only; creates a bound run directory')
    actions.add_argument('--known-load-check', type=Path, metavar='RUN_DIR',
                         help='run external known-load evidence')
    actions.add_argument('--pre-zero', type=Path, metavar='RUN_DIR',
                         help='run five bypass zero-current repetitions')
    actions.add_argument('--run-study', nargs='?', const='BLOCKED', metavar='RUN_DIR',
                         help='formal series-path acquisition')
    actions.add_argument('--post-zero', type=Path, metavar='RUN_DIR',
                         help='run five post-study zero-current repetitions')
    actions.add_argument('--verify-study', type=Path, metavar='RUN_DIR',
                         help='independently verify a complete run')
    actions.add_argument('--analyze-study', type=Path, metavar='RUN_DIR',
                         help='analyze a verified complete run')
    parser.add_argument('--confirm-load-wiring', action='store_true')
    parser.add_argument('--confirm-bypass-wiring', action='store_true')
    parser.add_argument('--confirm-series-wiring', action='store_true')
    parser.add_argument('--load-id')
    parser.add_argument('--dmm-current-ma', type=float)
    parser.add_argument('--build-report', type=Path, default=ROOT/'reports/p14/energy_build_final.json')
    parser.add_argument('--output', type=Path, default=ROOT/'reports/p14/study_preparation.json')
    args = parser.parse_args()
    if args.known_load_check and not args.confirm_load_wiring:
        parser.error('--confirm-load-wiring is required for known-load measurement')
    if args.known_load_check and (not args.load_id or args.dmm_current_ma is None):
        parser.error('--load-id and --dmm-current-ma are required')
    if (args.pre_zero or args.post_zero) and not args.confirm_bypass_wiring:
        parser.error('--confirm-bypass-wiring is required for a zero-current stage')
    if args.run_study == 'BLOCKED':
        parser.error('Fresh physical zero-current baseline and post-study drift protocol required; full collection not enabled')
    if args.run_study is not None and not args.confirm_series_wiring:
        parser.error('--confirm-series-wiring is required for formal acquisition')
    try:
        if args.prepare_study is not None:
            return prepare_study_run(args.prepare_study, args.build_report)
        if args.known_load_check is not None:
            return run_known_load_stage(
                args.known_load_check, args.build_report, args.load_id, args.dmm_current_ma
            )
        if args.pre_zero is not None:
            return run_zero_stage(args.pre_zero, "pre")
        if args.post_zero is not None:
            return run_zero_stage(args.post_zero, "post")
        if args.run_study is not None:
            return run_study_stage(Path(args.run_study), args.build_report)
        if args.verify_study is not None:
            return run_verify_stage(args.verify_study)
        if args.analyze_study is not None:
            return run_analyze_stage(args.analyze_study)
    except Exception as error:
        print(
            json.dumps(
                {"status": "FAIL_P14E_STAGE", "error": f"{type(error).__name__}: {error}"},
                indent=2,
            )
        )
        return 1
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    work = ROOT/'results/p14'/('study-check-' if args.run_check else 'study-preparation-')
    work = work.with_name(work.name+stamp)
    work.mkdir(parents=True, exist_ok=False)
    report = dict(status='P14E_PREPARING', seed=142, backbone_seed=42, commands=[], captures=[],
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        working_tree_dirty=bool(subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True).strip()),
        execution_command=[sys.executable,*sys.argv], absolute_energy='NOT_ESTABLISHED',
        formal_study='NOT_RUN',zero_drift='NOT_MEASURED',hardware='NOT_TOUCHED')
    touched, programmed, base, code = False, False, None, 1
    before, after = work/'flash-before.bin', work/'flash-restored.bin'

    def save():
        report['artifacts'] = {str(p):digest(p) for p in work.iterdir() if p.is_file() and p.name!='report.json'}
        content = json.dumps(report,indent=2)+'\n'
        (work/'report.json').write_text(content,encoding='utf-8',newline='\n')
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(content,encoding='utf-8',newline='\n')

    def run(command, label, timeout=40):
        path = work/(label+'.log')
        entry = dict(command=list(map(str,command)),log=str(path),exit_code=None)
        report['commands'].append(entry)
        try:
            with path.open('wb') as stream:
                process = subprocess.run(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,timeout=timeout)
            entry['exit_code'] = process.returncode
        finally:
            if path.exists(): entry['sha256'] = digest(path)
        if process.returncode: raise RuntimeError(label+': '+path.read_text(errors='replace'))

    try:
        build = json.loads(args.build_report.read_text())
        if build['status'] != 'PASS_P14D_SOFTWARE_BUILD': raise ValueError('Build must pass first')
        validate_build_identity(build,digest(args.build_report))
        for group in ('input_sha256','artifacts'):
            for path, expected in build[group].items():
                if digest(path) != expected: raise ValueError('Changed build input/artifact: '+path)
        provenance_path = ROOT/'reports/selected_replay.json'
        provenance = json.loads(provenance_path.read_text())
        sealed_path = ROOT/'reports/p13/delivery_manifest.json'
        if digest(sealed_path) != '84355473901184dc9834756f0d9caaed7f6e268ca2e05ae4d98c8897b4c42ce6':
            raise ValueError('Sealed P13 manifest changed')
        frozen_path = ROOT/'results/p13/parity/host_q15_decisions.csv'
        sealed = json.loads(sealed_path.read_text())
        if digest(frozen_path) != sealed['artifacts']['results/p13/parity/host_q15_decisions.csv']:
            raise ValueError('Frozen P13 reference changed')
        source, roster_path = ROOT/'results/selected-replay/inputs.u8', ROOT/'results/selected-replay/windows.csv'
        for path in (source,roster_path):
            key = str(path.relative_to(ROOT)).replace('/','\\')
            if digest(path) != provenance['artifacts'][key]: raise ValueError('Canonical replay source changed')
        with roster_path.open(newline='') as stream: roster = list(csv.DictReader(stream))
        selected, ids = select_inputs(source.read_bytes(),roster)
        binary = work/'inputs-256.u8'
        binary.write_bytes(selected)
        (work/'input-ids.json').write_text(json.dumps(ids,indent=2)+'\n',encoding='utf-8',newline='\n')
        plan = dict(input_rows=list(range(256)), input_sha256=digest(binary),
            selection='Original frozen prepared numeric row IDs 0..255; labels ignored',
            seed=142, modes=list(MODES), chunks=32, inputs_per_chunk=8,target_ms=1875,
            warmup='32 full-mode chunks, >=60 s accumulated active time; NOT continuous thermal soak',
            schedule=measurement_schedule(142),absolute_energy='NOT_ESTABLISHED')
        plan_path = work/'schedule.json'
        plan_path.write_text(json.dumps(plan,indent=2)+'\n',encoding='utf-8',newline='\n')
        reference = work/'host-decisions.csv'
        run([build['host_reference'],str(binary),str(reference),'256'],'host-reference')
        with reference.open(newline='') as stream:
            refs = {(int(r['row']),r['mode']):{k:int(v) for k,v in r.items() if k not in ('row','mode')}
                    for r in csv.DictReader(stream)}
        with frozen_path.open(newline='') as stream:
            frozen = {(int(r['row']),r['mode']):{k:int(v) for k,v in r.items() if k not in ('row','mode')}
                      for r in csv.DictReader(stream) if int(r['row']) < 256}
        if len(refs)!=1280 or refs != frozen or any(r['status'] for r in refs.values()):
            raise ValueError('256 x 5 Host-C decisions differ from frozen P13')
        report.update(status='PASS_P14E_PREPARATION',host_decisions_verified=1280,inputs=256,
                      schedule=str(plan_path),schedule_sha256=digest(plan_path),input_sha256=digest(binary),
                      build_report_sha256=digest(args.build_report), firmware_sha256=digest(build['firmware_bin']))
        report['input_files_sha256'] = {str(p):digest(p) for p in (
            Path(__file__),ROOT/'scripts/p14_study.py',ROOT/'scripts/run_p14_energy.py',
            ROOT/'scripts/p14_protocol.py',ROOT/'scripts/ina226_probe.py',args.build_report,
            provenance_path,source,roster_path,frozen_path,sealed_path,
            ROOT/'reports/P14_INA226_Calibration.md')}
        save()
        if args.run_check:
            address = build['mailbox_address']
            if not 0x20000000 <= address < address+MAILBOX_BYTES <= 0x20004800:
                raise ValueError('Unsafe mailbox address')
            if digest(P13_BIN) != P13_SHA: raise ValueError('Frozen restoration image changed')
            base = [p.replace('-work-area-size 0','-work-area-size 4096') for p in openocd_base(report)]
            report.update(status='P14E_CHECK_RUNNING',hardware='TOUCHED_CHECK_INCOMPLETE')
            touched = True
            run([*base,'-c',f'init; reset halt; echo [format {{P14_DEV_ID=0x%08x}} '
                f'[mrw 0xE0042000]]; dump_image {tcl_path(before)} 0x08000000 65536; shutdown'],'backup-original-flash')
            if (before.stat().st_size != 65536 or before.read_bytes()[:P13_BIN.stat().st_size] != P13_BIN.read_bytes()
                or 'P14_DEV_ID=0x20036410' not in (work/'backup-original-flash.log').read_text(errors='replace')):
                raise ValueError('Device identity or frozen P13 image mismatch')
            programmed = True
            run([*base,'-c',f'program {tcl_path(Path(build["firmware_elf"]))} verify reset exit'],'program-measurement-image')
            chunk = selected[:8*1152]
            upload = work/'check-inputs.u8'
            upload.write_bytes(chunk)
            for mode in range(5):
                tag = 'check-'+MODES[mode]
                params, armed = work/(tag+'-params.bin'), work/(tag+'-armed.bin')
                readback, raw = work/(tag+'-readback.bin'), work/(tag+'-capture.bin')
                params.write_bytes(struct.pack('<4I',mode,8,1875,fnv1a(chunk)))
                run([*base,'-c',f'init; halt; mww {address+12:#x} 0; load_image {tcl_path(upload)} {address+128:#x}; '
                    f'load_image {tcl_path(params)} {address+16:#x}; mww {address+8:#x} 0; '
                    f'dump_image {tcl_path(readback)} {address+128:#x} {len(chunk)}; '
                    f'dump_image {tcl_path(armed)} {address:#x} 32; shutdown'],tag+'-upload')
                if readback.read_bytes()!=chunk: raise ValueError('Input readback mismatch')
                validate_armed(armed.read_bytes(),mode,8,1875,fnv1a(chunk))
                run([*base,'-c',measurement_command(address,raw)],tag+'-run')
                blob = raw.read_bytes()
                result = decode_capture(blob)
                if blob[128:128+len(chunk)]!=chunk: raise ValueError('Captured inputs changed')
                validate_decisions(result,chunk,[refs[i,MODES[mode]] for i in range(8)],mode,1875)
                report['captures'].append(dict(tag=tag,mode_name=MODES[mode],raw=str(raw),raw_sha256=digest(raw),
                                               decision_parity='PASS',**result))
                print(f'{tag}: calls={result["calls"]} samples={result["sample_count"]} parity=PASS',flush=True)
                save()
            report.update(status='PASS_P14E_EIGHT_INPUT_CHECK',hardware='DIAGNOSTIC_CHECK_ONLY')
        code = 0
    except BaseException as error:
        report.update(status='FAIL_P14E_PREPARATION_OR_CHECK',error=f'{type(error).__name__}: {error}')
        code = 130 if isinstance(error,KeyboardInterrupt) else 1
    finally:
        if touched:
            recovery = recover_flash(run,base,before,after,programmed)
            report.update(recovery)
            if recovery['recovery_errors']:
                report['status'], code = 'FAIL_P14E_RECOVERY', 1
        report['exit_code'] = code
        save()
        print(json.dumps({k:report.get(k) for k in ('status','error','exit_code','host_decisions_verified',
                'formal_study','zero_drift','flash_restored_byte_exact')},indent=2))
    return code


if __name__ == '__main__':
    raise SystemExit(main())
