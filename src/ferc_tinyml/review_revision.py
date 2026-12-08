"""Evidence-bound analyses used in the manuscript review revision."""
from __future__ import annotations

from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from .study_metrics import aurc, risk_coverage_curve


SEEDS = (42, 43, 44, 45, 46)
MODES = ("B0", "B1", "B2", "P", "full")
TRANSITION_ORDER = (
    "wrong_to_right",
    "right_to_wrong",
    "right_to_right",
    "wrong_to_wrong",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _require_arrays(run: dict, keys: tuple[str, ...]) -> None:
    lengths = {len(np.asarray(run[key])) for key in keys}
    if len(lengths) != 1:
        raise ValueError("Route arrays have inconsistent lengths")


def summarize_route_transitions(runs: list[dict]) -> list[dict]:
    """Summarize base-to-corrected prediction transitions over fixed windows."""
    counts = {state: 0 for state in TRANSITION_ORDER}
    b2_accepted = {state: 0 for state in TRANSITION_ORDER}
    p_accepted = {state: 0 for state in TRANSITION_ORDER}
    p_accepted_errors = {state: 0 for state in TRANSITION_ORDER}

    for run in runs:
        _require_arrays(run, (
            "labels",
            "base_predictions",
            "corrected_predictions",
            "B2_accepted",
            "P_accepted",
        ))
        labels = np.asarray(run["labels"])
        base_correct = np.asarray(run["base_predictions"]) == labels
        corrected_correct = np.asarray(run["corrected_predictions"]) == labels
        states = {
            "wrong_to_right": ~base_correct & corrected_correct,
            "right_to_wrong": base_correct & ~corrected_correct,
            "right_to_right": base_correct & corrected_correct,
            "wrong_to_wrong": ~base_correct & ~corrected_correct,
        }
        accepted_b2 = np.asarray(run["B2_accepted"], dtype=bool)
        accepted_p = np.asarray(run["P_accepted"], dtype=bool)
        for state, mask in states.items():
            counts[state] += int(mask.sum())
            b2_accepted[state] += int((mask & accepted_b2).sum())
            p_accepted[state] += int((mask & accepted_p).sum())
            p_accepted_errors[state] += int(
                (mask & accepted_p & ~corrected_correct).sum())

    total = sum(counts.values())
    if total == 0:
        raise ValueError("Route transition input is empty")
    rows = []
    for state in TRANSITION_ORDER:
        count = counts[state]
        rows.append({
            "state": state,
            "windows": count,
            "fraction": count / total,
            "b2_accepted": b2_accepted[state],
            "b2_acceptance": (
                b2_accepted[state] / count if count else None),
            "p_accepted": p_accepted[state],
            "p_acceptance": p_accepted[state] / count if count else None,
            "p_accepted_errors": p_accepted_errors[state],
            "p_error_given_accepted": (
                p_accepted_errors[state] / p_accepted[state]
                if p_accepted[state] else None),
        })
    return rows


def _variant_metrics(run: dict, variant: str) -> dict:
    labels = np.asarray(run["labels"])
    if variant == "B2":
        predictions = np.asarray(run["base_predictions"])
        accepted = np.asarray(run["B2_accepted"], dtype=bool)
        macs = np.asarray(run["base_macs"], dtype=np.float64)
    elif variant == "P":
        predictions = np.asarray(run["corrected_predictions"])
        accepted = np.asarray(run["P_accepted"], dtype=bool)
        macs = np.asarray(run["corrected_macs"], dtype=np.float64)
    else:
        raise ValueError(variant)
    accepted_count = int(accepted.sum())
    errors = predictions != labels
    return {
        "accuracy": float((~errors).mean()),
        "acceptance": float(accepted.mean()),
        "selective_risk": (
            float(errors[accepted].mean()) if accepted_count else None),
        "mean_macs": float(macs.mean()),
        "accepted_count": accepted_count,
    }


def summarize_seed_effects(runs: list[dict]) -> list[dict]:
    rows = []
    for run in runs:
        b2 = _variant_metrics(run, "B2")
        p = _variant_metrics(run, "P")
        rows.append({
            "seed": int(run["seed"]),
            "B2": b2,
            "P": p,
            "P_minus_B2": {
                "accuracy": p["accuracy"] - b2["accuracy"],
                "acceptance": p["acceptance"] - b2["acceptance"],
                "selective_risk": (
                    p["selective_risk"] - b2["selective_risk"]
                    if p["selective_risk"] is not None
                    and b2["selective_risk"] is not None else None),
                "mean_macs": p["mean_macs"] - b2["mean_macs"],
            },
        })
    return rows


def summarize_subject_metrics(runs: list[dict]) -> list[dict]:
    """Report P-B2 subject effects by averaging fixed seeds within subject."""
    values = defaultdict(lambda: defaultdict(list))
    windows = defaultdict(list)
    for run in runs:
        _require_arrays(run, (
            "labels",
            "subject",
            "base_predictions",
            "corrected_predictions",
            "base_macs",
            "corrected_macs",
            "B2_accepted",
            "P_accepted",
        ))
        subjects = np.asarray(run["subject"])
        for subject in sorted(np.unique(subjects)):
            mask = subjects == subject
            subset = {
                key: np.asarray(value)[mask]
                for key, value in run.items()
                if hasattr(value, "__len__")
                and not isinstance(value, (str, bytes))
            }
            windows[int(subject)].append(len(subset["labels"]))
            for variant in ("B2", "P"):
                metrics = _variant_metrics(subset, variant)
                for key, value in metrics.items():
                    if value is not None:
                        values[int(subject)][variant, key].append(value)

    rows = []
    for subject in sorted(values):
        means = {
            (variant, key): (
                float(np.mean(items)) if items else None)
            for (variant, key), items in values[subject].items()
        }
        b2_acceptance = means.get(("B2", "acceptance"))
        p_acceptance = means.get(("P", "acceptance"))
        b2_risk = means.get(("B2", "selective_risk"))
        p_risk = means.get(("P", "selective_risk"))
        rows.append({
            "subject": subject,
            "windows_per_seed": float(np.mean(windows[subject])),
            "b2_accuracy": means.get(("B2", "accuracy")),
            "p_accuracy": means.get(("P", "accuracy")),
            "b2_acceptance": b2_acceptance,
            "p_acceptance": p_acceptance,
            "b2_risk": b2_risk,
            "p_risk": p_risk,
            "p_minus_b2_acceptance": (
                p_acceptance - b2_acceptance
                if p_acceptance is not None and b2_acceptance is not None
                else None),
            "p_minus_b2_risk": (
                p_risk - b2_risk
                if p_risk is not None and b2_risk is not None else None),
            "p_minus_b2_macs": (
                means[("P", "mean_macs")] - means[("B2", "mean_macs")]),
        })
    return rows


def summarize_risk_coverage(
        runs: list[dict], coverage_grid=(.25, .50, .75, 1.0)) -> dict:
    """Build a post-hoc risk-coverage diagnostic for B2 and P."""
    grid = np.asarray(coverage_grid, dtype=np.float64)
    if grid.ndim != 1 or not len(grid) or np.any(
            np.diff(grid) <= 0) or grid[0] <= 0 or grid[-1] > 1:
        raise ValueError("coverage_grid must increase within (0, 1]")
    policies = {}
    for variant in ("B2", "P"):
        curves = []
        aucs = []
        for run in runs:
            if variant == "B2":
                predictions = np.asarray(run["base_predictions"])
                scores = np.asarray(run["base_scores"], dtype=np.float64)
            else:
                predictions = np.asarray(run["corrected_predictions"])
                scores = np.asarray(
                    run["corrected_scores"], dtype=np.float64)
            errors = predictions != np.asarray(run["labels"])
            coverage, risk = risk_coverage_curve(scores, errors)
            curves.append(np.interp(grid, coverage, risk))
            aucs.append(aurc(scores, errors))
        policies[variant] = {
            "risk": np.mean(curves, axis=0).tolist(),
            "risk_std": (
                np.std(curves, axis=0, ddof=1).tolist()
                if len(curves) > 1 else [0.0] * len(grid)),
            "aurc_mean": float(np.mean(aucs)),
            "aurc_std": (
                float(np.std(aucs, ddof=1)) if len(aucs) > 1 else 0.0),
        }
    return {
        "coverage": grid.tolist(),
        "policies": policies,
        "scope": "POST_HOC_TEST_DIAGNOSTIC_NOT_CIC_CERTIFICATE",
        "seed_count": len(runs),
    }


def summarize_mcu_cycles(path: Path, required_modes=None) -> dict:
    path = Path(path)
    grouped = defaultdict(list)
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if "mode" not in (reader.fieldnames or ()) or (
                "cycles" not in (reader.fieldnames or ())):
            raise ValueError("MCU cycle CSV requires mode and cycles columns")
        for row in reader:
            mode = row["mode"].strip()
            if mode not in MODES:
                raise ValueError(f"Unexpected MCU mode: {mode}")
            grouped[mode].append(float(row["cycles"]))
    required = (
        tuple(mode for mode in MODES if mode in grouped)
        if required_modes is None else tuple(required_modes))
    if not grouped or set(grouped) != set(required):
        raise ValueError("MCU cycle CSV must contain every execution mode")
    counts = {mode: len(grouped[mode]) for mode in required}
    if len(set(counts.values())) != 1:
        raise ValueError("MCU cycle measurements must be balanced by mode")
    metrics = {}
    for mode in required:
        values = np.asarray(grouped[mode], dtype=np.float64)
        if not np.isfinite(values).all() or np.any(values <= 0):
            raise ValueError("MCU cycles must be finite and positive")
        metrics[mode] = {
            "count": int(len(values)),
            "mean": float(values.mean()),
            "p50": float(np.quantile(values, .50)),
            "p95": float(np.quantile(values, .95)),
            "min": float(values.min()),
            "max": float(values.max()),
        }
    return {
        "counts": counts,
        "metrics": metrics,
        "quantiles": {
            mode: {
                str(q): float(np.quantile(grouped[mode], q / 100))
                for q in (0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 100)
            }
            for mode in required
        },
    }


def _load_runs(root: Path) -> list[dict]:
    runs = []
    for seed in SEEDS:
        path = (
            root / "results" /
            f"m5-motionsense-five-seed-m2-s{seed}" /
            "test_routes.npz"
        )
        if not path.is_file():
            raise FileNotFoundError(path)
        with np.load(path, allow_pickle=False) as archive:
            run = {key: archive[key] for key in archive.files}
        run["seed"] = seed
        runs.append(run)
    return runs


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _write_quantiles(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("mode", "quantile", "cycles"))
        for mode in MODES:
            for quantile, value in payload["quantiles"][mode].items():
                writer.writerow((mode, quantile, f"{value:.6f}"))


def _write_markdown(path: Path, payload: dict) -> None:
    transitions = payload["route_transitions"]
    subjects = payload["subject_metrics"]
    effects = payload["seed_effects"]
    lines = [
        "# Review revision analyses",
        "",
        "These analyses reuse archived seeds 42-46 and do not retrain or",
        "select parameters. MotionSense windows remain dependent.",
        "",
        "## Base-to-corrected route transitions",
        "",
        "| State | Windows | P acceptance | P accepted error |",
        "|---|---:|---:|---:|",
    ]
    for row in transitions:
        risk = (
            "NULL" if row["p_error_given_accepted"] is None
            else f'{row["p_error_given_accepted"]:.4f}')
        lines.append(
            f'| {row["state"]} | {row["windows"]} | '
            f'{row["p_acceptance"]:.4f} | {risk} |')
    lines.extend([
        "",
        "## P-B2 seed effects",
        "",
        "| Seed | Acceptance | Selective risk | Mean MACs |",
        "|---:|---:|---:|---:|",
    ])
    for row in effects:
        diff = row["P_minus_B2"]
        lines.append(
            f'| {row["seed"]} | {diff["acceptance"]:.4f} | '
            f'{diff["selective_risk"]:.4f} | {diff["mean_macs"]:.2f} |')
    lines.extend([
        "",
        "## Subject-level P-B2 effects",
        "",
        "| Subject | Acceptance difference | Risk difference | MAC difference |",
        "|---:|---:|---:|---:|",
    ])
    for row in subjects:
        risk_difference = (
            "NULL" if row["p_minus_b2_risk"] is None
            else f'{row["p_minus_b2_risk"]:.4f}')
        lines.append(
            f'| {row["subject"]} | {row["p_minus_b2_acceptance"]:.4f} | '
            f'{risk_difference} | '
            f'{row["p_minus_b2_macs"]:.2f} |')
    lines.extend([
        "",
        "## MCU cycle distribution",
        "",
        "| Mode | Count | Mean | p50 | p95 |",
        "|---|---:|---:|---:|---:|",
    ])
    for mode in MODES:
        row = payload["mcu_cycles"]["metrics"][mode]
        lines.append(
            f'| {mode} | {row["count"]} | {row["mean"]:.0f} | '
            f'{row["p50"]:.0f} | {row["p95"]:.0f} |')
    lines.extend([
        "",
        "The 23,490 routing evaluations are five repeated model-seed",
        "evaluations of 4,698 windows, not independent people. The MCU",
        "distribution comes from one frozen deployed policy and cannot",
        "produce five-seed device cycles.",
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def build_review_revision_outputs(root: Path) -> dict:
    root = Path(root).resolve()
    runs = _load_runs(root)
    cycles_path = (
        root / "results" / "selected-replay" /
        "device-selected-responses.csv"
    )
    if not cycles_path.is_file():
        raise FileNotFoundError(cycles_path)
    payload = {
        "status": "PASS_REVIEW_REVISION_ANALYSIS",
        "seeds": list(SEEDS),
        "unique_test_windows": 4698,
        "dependent_seed_evaluations": 23490,
        "route_transitions": summarize_route_transitions(runs),
        "risk_coverage": summarize_risk_coverage(
            runs, coverage_grid=np.linspace(.10, 1.0, 91)),
        "seed_effects": summarize_seed_effects(runs),
        "subject_metrics": summarize_subject_metrics(runs),
        "mcu_cycles": summarize_mcu_cycles(
            cycles_path, required_modes=MODES),
        "source_hashes": {
            **{
                f"test_routes_s{seed}": _sha256(
                    root / "results" /
                    f"m5-motionsense-five-seed-m2-s{seed}" /
                    "test_routes.npz")
                for seed in SEEDS
            },
            "device_selected_responses": _sha256(cycles_path),
        },
        "boundaries": {
            "matched_coverage_experiment": "NOT_PERFORMED",
            "full_cic_candidate_curve": "NOT_PERFORMED",
            "mcu_component_cycle_breakdown": "NOT_MEASURED",
            "mcu_seed_count": 1,
            "har_iid_risk_guarantee": False,
        },
    }
    source_data = root / "papers" / "manuscript_docx" / "source_data"
    source_data_zh = (
        root / "papers" / "manuscript_docx" / "source_data_zh")
    review_json = source_data / "review_revision.json"
    _write_json(review_json, payload)
    _write_json(source_data_zh / "review_revision.json", payload)
    _write_quantiles(
        source_data / "fig4_mcu_cycles_quantiles.csv", payload["mcu_cycles"])
    _write_quantiles(
        source_data_zh / "fig4_mcu_cycles_quantiles.csv",
        payload["mcu_cycles"])
    _write_json(root / "reports" / "review_revision_results.json", payload)
    _write_markdown(
        root / "reports" / "review_revision_results.md", payload)
    return payload
