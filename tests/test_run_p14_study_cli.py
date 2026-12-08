import json
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT/"scripts/run_p14_study.py"


def run_cli(*args):
    return subprocess.run(
        [sys.executable, str(CLI), *map(str, args)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )


@pytest.mark.parametrize(
    "args",
    [
        ["--pre-zero", "run"],
        ["--post-zero", "run"],
        ["--known-load-check", "run", "--confirm-load-wiring"],
        [
            "--known-load-check",
            "run",
            "--confirm-load-wiring",
            "--load-id",
            "100-ohm",
        ],
    ],
)
def test_physical_stage_requires_explicit_confirmation_and_metadata(args):
    result = run_cli(*args)
    assert result.returncode == 2
    assert "required" in result.stderr.lower() or "confirm" in result.stderr.lower()


def test_pre_zero_rejects_an_unprepared_run_before_hardware(tmp_path):
    result = run_cli("--pre-zero", tmp_path, "--confirm-bypass-wiring")
    assert result.returncode != 0
    assert "run.json" in (result.stdout + result.stderr)


def test_cli_help_exposes_all_staged_commands():
    result = run_cli("--help")
    assert result.returncode == 0
    for option in (
        "--prepare-study",
        "--known-load-check",
        "--pre-zero",
        "--run-study",
        "--post-zero",
        "--verify-study",
        "--analyze-study",
    ):
        assert option in result.stdout


def test_prepare_creates_bound_run_without_touching_hardware(tmp_path):
    run_dir = tmp_path/"full-study"
    result = run_cli("--prepare-study", run_dir)
    assert result.returncode == 0, result.stdout + result.stderr
    assert (run_dir/"run.json").is_file()
    assert (run_dir/"checkpoint.json").is_file()
    assert (run_dir/"schedule.json").is_file()
    assert (run_dir/"inputs-256.u8").is_file()
    assert (run_dir/"host-decisions.csv").is_file()
    identity = json.loads((run_dir/"run.json").read_text())
    assert identity["metadata"]["warmup_chunks"] == 32
    assert identity["metadata"]["study_chunks"] == 800
    assert identity["metadata"]["hardware"] == "NOT_TOUCHED"


def test_post_zero_refuses_an_incomplete_study_before_hardware(tmp_path):
    run_dir = tmp_path/"full-study"
    prepared = run_cli("--prepare-study", run_dir)
    assert prepared.returncode == 0, prepared.stdout + prepared.stderr
    result = run_cli("--post-zero", run_dir, "--confirm-bypass-wiring")
    assert result.returncode != 0
    assert "800" in (result.stdout + result.stderr)


def test_pre_zero_refuses_missing_known_load_gate_before_hardware(tmp_path):
    run_dir = tmp_path/"full-study"
    prepared = run_cli("--prepare-study", run_dir)
    assert prepared.returncode == 0, prepared.stdout + prepared.stderr
    result = run_cli("--pre-zero", run_dir, "--confirm-bypass-wiring")
    assert result.returncode != 0
    assert "known-load" in (result.stdout + result.stderr)


def test_run_study_requires_fresh_valid_pre_zero_before_programming(tmp_path):
    run_dir = tmp_path/"full-study"
    prepared = run_cli("--prepare-study", run_dir)
    assert prepared.returncode == 0, prepared.stdout + prepared.stderr
    result = run_cli(
        "--run-study", run_dir, "--confirm-series-wiring"
    )
    assert result.returncode != 0
    assert "passing known-load gate" in (result.stdout + result.stderr)


def test_verify_study_rejects_an_incomplete_run_without_hardware(tmp_path):
    result = run_cli("--verify-study", tmp_path)
    assert result.returncode != 0
    assert "schedule.json" in (result.stdout + result.stderr)
