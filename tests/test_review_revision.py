from pathlib import Path
import csv
import json

import numpy as np
import pytest

from ferc_tinyml.review_revision import (
    build_review_revision_outputs,
    summarize_mcu_cycles,
    summarize_risk_coverage,
    summarize_route_transitions,
    summarize_subject_metrics,
)


def _route_fixture():
    return {
        "seed": 42,
        "labels": np.array([0, 0, 0, 0], dtype=np.int64),
        "subject": np.array([1, 1, 2, 2], dtype=np.int64),
        "base_predictions": np.array([1, 1, 0, 0], dtype=np.int64),
        "corrected_predictions": np.array([0, 1, 0, 1], dtype=np.int64),
        "base_scores": np.array([.8, .7, .2, .3], dtype=np.float64),
        "corrected_scores": np.array([.6, .5, .1, .4], dtype=np.float64),
        "base_exits": np.array([0, 1, 0, 1], dtype=np.int64),
        "corrected_exits": np.array([1, 2, 0, 1], dtype=np.int64),
        "base_macs": np.array([10, 20, 10, 20], dtype=np.int64),
        "corrected_macs": np.array([20, 30, 10, 20], dtype=np.int64),
        "B2_accepted": np.array([True, False, True, False]),
        "P_accepted": np.array([True, True, False, False]),
    }


def test_route_transitions_preserve_repair_damage_and_gate_outcomes():
    result = summarize_route_transitions([_route_fixture()])
    rows = {row["state"]: row for row in result}

    assert sum(row["windows"] for row in result) == 4
    assert rows["wrong_to_right"]["windows"] == 1
    assert rows["wrong_to_wrong"]["windows"] == 1
    assert rows["right_to_right"]["windows"] == 1
    assert rows["right_to_wrong"]["windows"] == 1
    assert rows["wrong_to_right"]["p_acceptance"] == 1.0
    assert rows["wrong_to_wrong"]["p_acceptance"] == 1.0
    assert rows["right_to_right"]["p_acceptance"] == 0.0
    assert rows["right_to_wrong"]["b2_acceptance"] == 0.0


def test_subject_metrics_report_paired_b2_differences():
    first = _route_fixture()
    second = {key: value.copy() if hasattr(value, "copy") else value
              for key, value in first.items()}
    second["seed"] = 43
    rows = summarize_subject_metrics([first, second])
    by_subject = {row["subject"]: row for row in rows}

    assert set(by_subject) == {1, 2}
    assert by_subject[1]["p_acceptance"] == pytest.approx(1.0)
    assert by_subject[1]["b2_acceptance"] == pytest.approx(.5)
    assert by_subject[1]["p_risk"] == pytest.approx(.5)
    assert by_subject[2]["p_acceptance"] == pytest.approx(0.0)
    assert by_subject[2]["b2_risk"] == pytest.approx(0.0)


def test_mcu_cycle_summary_requires_balanced_mode_counts(tmp_path):
    path = tmp_path / "cycles.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["mode", "cycles"])
        writer.writerows([
            ("B0", 100),
            ("B0", 200),
            ("P", 150),
            ("P", 250),
        ])

    summary = summarize_mcu_cycles(path)
    assert summary["counts"] == {"B0": 2, "P": 2}
    assert summary["metrics"]["B0"]["mean"] == 150.0
    assert summary["metrics"]["P"]["p95"] == pytest.approx(245.0)

    with path.open("a", encoding="utf-8", newline="") as handle:
        csv.writer(handle, lineterminator="\n").writerow(("P", 300))
    with pytest.raises(ValueError, match="balanced"):
        summarize_mcu_cycles(path)


def test_risk_coverage_is_labeled_as_diagnostic_and_keeps_both_policies():
    summary = summarize_risk_coverage([_route_fixture()])
    assert summary["coverage"] == pytest.approx(
        [.25, .50, .75, 1.0])
    assert summary["policies"]["B2"]["risk"][-1] == pytest.approx(.50)
    assert summary["policies"]["P"]["risk"][-1] == pytest.approx(.50)
    assert summary["scope"] == "POST_HOC_TEST_DIAGNOSTIC_NOT_CIC_CERTIFICATE"


def test_build_outputs_are_deterministic(tmp_path):
    root = tmp_path
    result_root = root / "results"
    for seed in (42, 43, 44, 45, 46):
        target = result_root / f"m5-motionsense-five-seed-m2-s{seed}"
        target.mkdir(parents=True)
        fixture = _route_fixture()
        fixture["seed"] = seed
        np.savez(target / "test_routes.npz", **fixture)

    device = root / "results" / "selected-replay"
    device.mkdir(parents=True)
    cycles = device / "device-selected-responses.csv"
    with cycles.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["mode", "cycles"])
        for mode in ("B0", "B1", "B2", "P", "full"):
            writer.writerows((mode, value) for value in (100, 150, 200))

    build_review_revision_outputs(root)
    first = {}
    for relative in (
            "papers/manuscript_docx/source_data/review_revision.json",
            "reports/review_revision_results.json"):
        first[relative] = (root / relative).read_bytes()
    build_review_revision_outputs(root)
    for relative, content in first.items():
        assert (root / relative).read_bytes() == content
    payload = json.loads(first[
        "papers/manuscript_docx/source_data/review_revision.json"])
    assert payload["seeds"] == [42, 43, 44, 45, 46]
    assert payload["mcu_cycles"]["counts"]["P"] == 3
