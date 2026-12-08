from copy import deepcopy

from ferc_tinyml.expanded_aggregation import (
    DATASETS,
    STUDY_IDS,
    aggregate_expansion,
    write_expansion_report,
)


def _summary(passed=True, nonnull=5):
    values = {
        "P-B2 acceptance > 0": 4,
        "P-B2 selective risk < 0": 4,
        "P-B2 mean MACs < 0": 4,
        "P-B2 accuracy >= -0.01": 5,
        "B2 and P CIC non-NULL": nonnull,
    }
    if not passed:
        values["P-B2 selective risk < 0"] = 2
    variant = {
        metric: {"mean": 1.0, "std": 0.0, "min": 1.0, "max": 1.0}
        for metric in (
            "accuracy", "acceptance_rate", "selective_risk",
            "mean_total_macs",
        )
    }
    return {
        "status": "PASS" if passed else "FAIL",
        "seed_count": 5,
        "test_subjects": [1, 2, 3],
        "success_protocol": {
            "required_positive_seeds": 4,
            "criteria": values,
        },
        "eefp_activation_count": 5,
        "eefp_fallback_count": 0,
        "variant_summary": {
            name: deepcopy(variant) for name in ("B0", "B1", "B2", "P")
        },
        "subject_cluster_bootstrap": {
            "accuracy": {
                "mean": 0.0, "ci_low": -0.1, "ci_high": 0.1,
                "clusters": 3, "replications": 2000,
            },
        },
    }


def _fixture():
    return {
        dataset: [
            _summary(passed=(dataset != "kuhar"))
            for _ in STUDY_IDS[dataset]
        ]
        for dataset in DATASETS
    }


def test_failed_results_remain_but_do_not_enter_positive_support():
    result = aggregate_expansion(_fixture())
    by_name = {item["dataset"]: item for item in result["datasets"]}
    assert by_name["kuhar"]["paper_positive_support"] is False
    assert by_name["kuhar"]["studies"][0]["status"] == "FAIL"
    assert by_name["harth"]["paper_positive_support"] is True
    assert all(item["all_executed_outcomes_retained"] for item in result["datasets"])


def test_hhar_requires_two_passing_rotations_and_complete_nonnull():
    summaries = _fixture()
    summaries["hhar"] = [
        _summary(passed=True, nonnull=5),
        _summary(passed=True, nonnull=5),
        _summary(passed=False, nonnull=5),
    ]
    result = aggregate_expansion(summaries)
    hhar = next(item for item in result["datasets"] if item["dataset"] == "hhar")
    assert hhar["paper_positive_support"] is True

    summaries["hhar"][1] = _summary(passed=True, nonnull=4)
    result = aggregate_expansion(summaries)
    hhar = next(item for item in result["datasets"] if item["dataset"] == "hhar")
    assert hhar["paper_positive_support"] is False


def test_report_writes_machine_readable_outcomes_and_hashes(tmp_path):
    import csv
    import hashlib
    import json

    result = aggregate_expansion(_fixture())
    output = tmp_path / "report"
    write_expansion_report(result, output)
    with (output / "five_dataset_expansion.csv").open(
            encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 7
    assert {row["dataset"] for row in rows} == set(DATASETS)
    manifest = json.loads(
        (output / "manifest.json").read_text(encoding="utf-8"))
    assert set(manifest["artifacts"]) == {
        "five_dataset_expansion.csv",
        "five_dataset_expansion.json",
        "five_dataset_expansion.md",
    }
    for name, expected in manifest["artifacts"].items():
        actual = hashlib.sha256((output / name).read_bytes()).hexdigest()
        assert actual == expected
