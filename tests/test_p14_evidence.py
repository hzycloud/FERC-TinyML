import importlib.util
import json
import math
from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT/"scripts/p14_evidence.py"


def evidence():
    sys.path.insert(0, str(ROOT/"scripts"))
    spec = importlib.util.spec_from_file_location("p14_evidence", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def config():
    return evidence().load_study_config(ROOT/"configs/p14_study.json")


def known_report(shunt_uv=2975.0, *, samples=32, status="CAPTURED_INA226_RAW",
                 flash_unchanged=True):
    payload = {
        "status": status,
        "exit_code": 0,
        "flash_unchanged": flash_unchanged,
        "analog_check_requested": True,
        "devices": [{
            "address": 0x44,
            "manufacturer": 0x5449,
            "die": 0x2260,
            "config": 0x4127,
        }],
        "analog_check": {
            "status": "CAPTURED_INA226_RAW",
            "samples": [
                {
                    "index": index,
                    "shunt_uv": shunt_uv,
                    "bus_voltage_v": 5.3,
                    "mask_raw": 8,
                }
                for index in range(samples)
            ],
            "shunt_uv": {"min": shunt_uv, "max": shunt_uv, "mean": shunt_uv},
            "bus_voltage_v": {"min": 5.3, "max": 5.3, "mean": 5.3},
            "current": "NOT_CALIBRATED_OR_MEASURED",
            "energy": "NOT_MEASURED",
        },
    }
    return payload


def known_reports(shunt_uv=2975.0, count=3):
    return [known_report(shunt_uv) for _ in range(count)]


def test_study_config_freezes_the_approved_thresholds_and_reference():
    loaded = config()
    assert loaded["protocol"] == "P14E_FULL_STUDY_V1"
    assert loaded["known_load_relative_error_max"] == 0.05
    assert loaded["pre_zero_max_age_hours"] == 24
    assert loaded["retry_limit"] == 2
    assert loaded["retry_wait_seconds"] == 2
    assert loaded["warmup_chunks"] == 32
    assert loaded["study_chunks"] == 800
    assert loaded["target_ms"] == 1875
    assert loaded["seed"] == 142
    assert loaded["zero_gate_config_sha256"] == (
        "79896c143830c048fda005c6bd0d769cc0f3156de115d5ff567a46c4405b7316"
    )


def test_known_load_requires_three_consistent_repetitions():
    result = evidence().summarize_known_load(
        known_reports(shunt_uv=2975.0, count=3), 31.1, config()
    )
    assert result["status"] == "PASS_KNOWN_LOAD_CHECK"
    assert result["repetitions"] == 3
    assert result["samples_per_repetition"] == 32
    assert 1.5 < result["relative_error_percent"] < 2.0
    assert result["absolute_energy"] == "NOT_ESTABLISHED"
    assert "NOT joules" in result["limitations"]


@pytest.mark.parametrize(
    "fault",
    [
        "fewer",
        "error",
        "nan",
        "wrong_status",
        "short_samples",
        "flash_changed",
        "identity",
        "dmm",
    ],
)
def test_known_load_fails_closed(fault):
    reports = known_reports(shunt_uv=2975.0, count=3)
    dmm_current_ma = 31.1
    if fault == "fewer":
        reports = reports[:2]
    if fault == "error":
        reports[1]["analog_check"]["shunt_uv"]["mean"] = 3500.0
    if fault == "nan":
        reports[1]["analog_check"]["shunt_uv"]["mean"] = float("nan")
    if fault == "wrong_status":
        reports[1]["status"] = "FAIL_INA226_PROBE"
    if fault == "short_samples":
        reports[1]["analog_check"]["samples"] = reports[1]["analog_check"]["samples"][:-1]
    if fault == "flash_changed":
        reports[1]["flash_unchanged"] = False
    if fault == "identity":
        reports[1]["devices"][0]["die"] = 0
    if fault == "dmm":
        dmm_current_ma = float("nan")
    with pytest.raises(ValueError):
        evidence().summarize_known_load(reports, dmm_current_ma, config())


def test_config_rejects_threshold_changes(tmp_path):
    source = json.loads((ROOT/"configs/p14_study.json").read_text())
    source["study_chunks"] = 799
    changed = tmp_path/"p14_study.json"
    changed.write_text(json.dumps(source))
    with pytest.raises(ValueError):
        evidence().load_study_config(changed)


def zero_report(mean_uv=-7.5, bus_v=5.3):
    values = [mean_uv - 1.0, mean_uv + 1.0] * 16
    report = known_report(shunt_uv=mean_uv)
    for index, sample in enumerate(report["analog_check"]["samples"]):
        sample["shunt_uv"] = values[index]
        sample["bus_voltage_v"] = bus_v
    report["analog_check"]["shunt_uv"] = {
        "min": min(values),
        "max": max(values),
        "mean": mean_uv,
    }
    report["analog_check"]["bus_voltage_v"] = {
        "min": bus_v,
        "max": bus_v,
        "mean": bus_v,
    }
    return report


def zero_reports(mean_uv=-7.5, bus_v=5.3):
    return [zero_report(mean_uv, bus_v) for _ in range(5)]


def mutate_zero_fault(pre, post, fault):
    if fault == "sample":
        pre["repetitions"][0]["samples"][0] = -30.0
        pre["repetitions"][0]["sample_min_uv"] = -30.0
    if fault == "sd":
        values = [-20.0, 5.0] * 16
        pre["repetitions"][0]["samples"] = values
        pre["repetitions"][0]["sample_sd_uv"] = 12.75
    if fault == "range":
        pre["repetition_mean_range_uv"] = 5.1
    if fault == "shift":
        post["pooled_shunt_mean_uv"] = -12.6
    if fault == "bus":
        post["pooled_raw_bus_mean_v"] = 5.5


def test_zero_passes_only_inside_predeclared_sample_and_drift_gates():
    cfg = config()
    pre = evidence().summarize_zero(zero_reports(mean_uv=-7.5), cfg, "pre")
    post = evidence().summarize_zero(zero_reports(mean_uv=-8.0), cfg, "post")
    result = evidence().validate_zero_pair(pre, post, cfg)
    assert result["status"] == "PASS_ZERO_PAIR"
    assert result["pre_pooled_shunt_mean_uv"] == -7.5
    assert result["post_pooled_shunt_mean_uv"] == -8.0
    assert result["absolute_energy"] == "NOT_ESTABLISHED"


@pytest.mark.parametrize("fault", ["sample", "sd", "range", "shift", "bus"])
def test_zero_rejects_each_gate(fault):
    cfg = config()
    pre = evidence().summarize_zero(zero_reports(mean_uv=-7.5), cfg, "pre")
    post = evidence().summarize_zero(zero_reports(mean_uv=-8.0), cfg, "post")
    mutate_zero_fault(pre, post, fault)
    with pytest.raises(ValueError):
        evidence().validate_zero_pair(pre, post, cfg)


@pytest.mark.parametrize("fault", ["count", "phase", "status", "flash"])
def test_zero_summary_rejects_structural_faults(fault):
    reports = zero_reports()
    phase = "pre"
    if fault == "count":
        reports = reports[:4]
    if fault == "phase":
        phase = "middle"
    if fault == "status":
        reports[2]["status"] = "FAIL_INA226_PROBE"
    if fault == "flash":
        reports[2]["flash_unchanged"] = False
    with pytest.raises(ValueError):
        evidence().summarize_zero(reports, config(), phase)


def test_zero_pair_refuses_a_changed_gate_config():
    cfg = config()
    pre = evidence().summarize_zero(zero_reports(mean_uv=-7.5), cfg, "pre")
    post = evidence().summarize_zero(zero_reports(mean_uv=-8.0), cfg, "post")
    changed = dict(cfg)
    changed["zero_gate_config"] = "configs/not-the-sealed-gates.json"
    with pytest.raises(ValueError):
        evidence().validate_zero_pair(pre, post, changed)


def test_single_zero_summary_can_be_validated_before_the_post_stage():
    cfg = config()
    pre = evidence().summarize_zero(zero_reports(mean_uv=-7.5), cfg, "pre")
    asserted = evidence().validate_zero_summary(pre, cfg)
    assert asserted["status"] == "PASS_ZERO_SAMPLES"
    assert asserted["phase"] == "pre"
