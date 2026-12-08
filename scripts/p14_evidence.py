"""Fail-closed P14-E evidence gates; emits instrument-relative values only."""
import json
import hashlib
import math
from pathlib import Path


EXPECTED_CONFIG = {
    "protocol": "P14E_FULL_STUDY_V1",
    "zero_gate_config": "configs/p14_zero_drift.json",
    "zero_gate_config_sha256": (
        "79896c143830c048fda005c6bd0d769cc0f3156de115d5ff567a46c4405b7316"
    ),
    "known_load_repetitions": 3,
    "known_load_samples_per_repetition": 32,
    "known_load_relative_error_max": 0.05,
    "shunt_slope_uv_per_a": 94353.66174621294,
    "shunt_offset_uv": -8.16032180987228,
    "pre_zero_max_age_hours": 24,
    "retry_limit": 2,
    "retry_wait_seconds": 2,
    "warmup_chunks": 32,
    "study_chunks": 800,
    "target_ms": 1875,
    "seed": 142,
    "absolute_energy": "NOT_ESTABLISHED",
}


def load_study_config(path):
    path = Path(path)
    value = json.loads(path.read_text(encoding="utf-8"))
    if value != EXPECTED_CONFIG:
        raise ValueError("P14-E study configuration changed from the approved contract")
    return value


def _valid_report(report, sample_count):
    if not isinstance(report, dict):
        raise ValueError("Evidence report is not an object")
    if report.get("status") != "CAPTURED_INA226_RAW" or report.get("exit_code") != 0:
        raise ValueError("Evidence capture did not complete successfully")
    if report.get("flash_unchanged") is not True or report.get("analog_check_requested") is not True:
        raise ValueError("Evidence capture changed Flash or did not request analog data")
    devices = report.get("devices")
    if (
        not isinstance(devices, list)
        or len(devices) != 1
        or devices[0].get("address") != 0x44
        or devices[0].get("manufacturer") != 0x5449
        or devices[0].get("die") != 0x2260
        or devices[0].get("config") != 0x4127
    ):
        raise ValueError("Unexpected INA226 identity or configuration")
    analog = report.get("analog_check")
    if not isinstance(analog, dict):
        raise ValueError("Missing analog capture")
    samples = analog.get("samples")
    if not isinstance(samples, list) or len(samples) != sample_count:
        raise ValueError("Incomplete INA226 sample set")
    values = []
    for index, sample in enumerate(samples):
        if sample.get("index") != index or not int(sample.get("mask_raw", 0)) & 8:
            raise ValueError("Invalid INA226 sample order or conversion state")
        value = float(sample.get("shunt_uv"))
        if not math.isfinite(value):
            raise ValueError("Nonfinite INA226 shunt sample")
        values.append(value)
    reported = float(analog.get("shunt_uv", {}).get("mean"))
    if not math.isfinite(reported) or abs(sum(values) / len(values) - reported) > 1e-9:
        raise ValueError("Reported INA226 shunt mean differs from preserved samples")
    return reported


def summarize_known_load(reports, dmm_current_ma, config):
    required = config["known_load_repetitions"]
    per_report = config["known_load_samples_per_repetition"]
    if not isinstance(reports, list) or len(reports) < required:
        raise ValueError("Insufficient independent known-load repetitions")
    dmm = float(dmm_current_ma)
    if not math.isfinite(dmm) or dmm <= 0:
        raise ValueError("Positive finite DMM current is required")
    shunt_means_uv = [_valid_report(report, per_report) for report in reports]
    currents_ma = [
        (value - config["shunt_offset_uv"]) / config["shunt_slope_uv_per_a"] * 1000
        for value in shunt_means_uv
    ]
    if any(not math.isfinite(value) or value <= 0 for value in currents_ma):
        raise ValueError("Mapped known-load current is not positive and finite")
    relative_errors = [abs(value - dmm) / dmm for value in currents_ma]
    gate = config["known_load_relative_error_max"]
    if max(relative_errors) > gate:
        raise ValueError(
            f"Known-load current error exceeds the frozen {gate:.0%} gate: "
            f"{max(relative_errors):.4%}"
        )
    mean_ma = sum(currents_ma) / len(currents_ma)
    return {
        "status": "PASS_KNOWN_LOAD_CHECK",
        "repetitions": len(reports),
        "samples_per_repetition": per_report,
        "shunt_mean_uv_per_repetition": shunt_means_uv,
        "mapped_current_ma_per_repetition": currents_ma,
        "mapped_current_mean_ma": mean_ma,
        "dmm_current_ma": dmm,
        "relative_error_percent": abs(mean_ma - dmm) / dmm * 100,
        "relative_error_max_percent": max(relative_errors) * 100,
        "acceptance": {"relative_error_max": gate},
        "calibration": "INSTRUMENT_RELATIVE_ONLY",
        "absolute_energy": "NOT_ESTABLISHED",
        "limitations": (
            "Handheld DMM reference has no established traceability. "
            "The mapped current is not an absolute calibration and is NOT joules."
        ),
    }


def summarize_zero(reports, config, phase):
    if phase not in ("pre", "post"):
        raise ValueError("Zero phase must be pre or post")
    required = 5
    expected_samples = 32
    if not isinstance(reports, list) or len(reports) != required:
        raise ValueError(f"Exactly {required} zero-current repetitions are required")
    repetitions = []
    all_shunt, all_bus = [], []
    for report in reports:
        _valid_report(report, expected_samples)
        analog = report["analog_check"]
        shunt = [float(sample["shunt_uv"]) for sample in analog["samples"]]
        bus = [float(sample["bus_voltage_v"]) for sample in analog["samples"]]
        if any(not math.isfinite(value) for value in bus):
            raise ValueError("Nonfinite raw bus observation")
        mean_uv = sum(shunt) / expected_samples
        variance = sum((value - mean_uv) ** 2 for value in shunt) / (expected_samples - 1)
        repetitions.append(
            {
                "samples": shunt,
                "sample_count": expected_samples,
                "shunt_mean_uv": mean_uv,
                "sample_sd_uv": math.sqrt(variance),
                "sample_min_uv": min(shunt),
                "sample_max_uv": max(shunt),
                "raw_bus_mean_v": sum(bus) / expected_samples,
            }
        )
        all_shunt.extend(shunt)
        all_bus.extend(bus)
    means = [row["shunt_mean_uv"] for row in repetitions]
    return {
        "status": "ZERO_SAMPLES_SUMMARIZED",
        "phase": phase,
        "repetitions": repetitions,
        "sample_count": len(all_shunt),
        "pooled_shunt_mean_uv": sum(all_shunt) / len(all_shunt),
        "repetition_mean_range_uv": max(means) - min(means),
        "pooled_raw_bus_mean_v": sum(all_bus) / len(all_bus),
        "absolute_energy": "NOT_ESTABLISHED",
    }


def _validate_zero_gate_config(config):
    zero_config_path = Path(config["zero_gate_config"])
    try:
        observed_hash = hashlib.sha256(zero_config_path.read_bytes()).hexdigest()
    except OSError as error:
        raise ValueError("Zero gate configuration is unavailable") from error
    if observed_hash != config["zero_gate_config_sha256"]:
        raise ValueError("Zero gate configuration hash differs from the approved contract")
    return zero_config_path


def validate_zero_summary(summary, config):
    zero_config_path = _validate_zero_gate_config(config)
    if summary.get("phase") not in ("pre", "post"):
        raise ValueError("Zero summary phase is invalid")
    if summary.get("status") != "ZERO_SAMPLES_SUMMARIZED":
        raise ValueError("Zero summary is incomplete")
    repeated = summary.get("repetitions", [])
    if len(repeated) != 5 or summary.get("sample_count") != 160:
        raise ValueError("Zero summary requires 5 x 32 retained samples")
    for repetition in repeated:
        if repetition.get("sample_count") != 32 or len(repetition.get("samples", [])) != 32:
            raise ValueError("Incomplete zero repetition")
        if repetition["sample_min_uv"] < -20 or repetition["sample_max_uv"] > 20:
            raise ValueError("Zero sample exceeds the fixed +/-20 uV gate")
        if repetition["sample_sd_uv"] > 2.5:
            raise ValueError("Zero within-repetition SD exceeds 2.5 uV")
        if not 4.5 <= repetition["raw_bus_mean_v"] <= 6.0:
            raise ValueError("Raw bus mean is outside the 4.5..6.0 V sanity bound")
    if summary["repetition_mean_range_uv"] > 5:
        raise ValueError("Zero repetition-mean range exceeds 5 uV")
    return {
        "status": "PASS_ZERO_SAMPLES",
        "phase": summary["phase"],
        "pooled_shunt_mean_uv": summary["pooled_shunt_mean_uv"],
        "repetition_mean_range_uv": summary["repetition_mean_range_uv"],
        "pooled_raw_bus_mean_v": summary["pooled_raw_bus_mean_v"],
        "gate_config": str(zero_config_path),
        "absolute_energy": "NOT_ESTABLISHED",
    }


def validate_zero_pair(pre, post, config):
    if pre.get("phase") != "pre" or post.get("phase") != "post":
        raise ValueError("Zero pair has the wrong phase order")
    validate_zero_summary(pre, config)
    validate_zero_summary(post, config)
    pre_mean = float(pre["pooled_shunt_mean_uv"])
    post_mean = float(post["pooled_shunt_mean_uv"])
    pre_bus = float(pre["pooled_raw_bus_mean_v"])
    post_bus = float(post["pooled_raw_bus_mean_v"])
    shift_uv = abs(post_mean - pre_mean)
    bus_shift = abs(post_bus - pre_bus) / pre_bus
    if not math.isfinite(shift_uv) or shift_uv > 5:
        raise ValueError("Pre/post zero shunt mean shift exceeds 5 uV")
    if not math.isfinite(bus_shift) or bus_shift > 0.02:
        raise ValueError("Pre/post raw bus mean shift exceeds 2%")
    return {
        "status": "PASS_ZERO_PAIR",
        "pre_pooled_shunt_mean_uv": pre_mean,
        "post_pooled_shunt_mean_uv": post_mean,
        "absolute_mean_shift_uv": shift_uv,
        "pre_pooled_raw_bus_mean_v": pre_bus,
        "post_pooled_raw_bus_mean_v": post_bus,
        "raw_bus_relative_shift": bus_shift,
        "gate_config": config["zero_gate_config"],
        "calibration": "INSTRUMENT_RELATIVE_ONLY",
        "absolute_energy": "NOT_ESTABLISHED",
    }
