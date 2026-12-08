"""Aggregate the frozen five-dataset expansion without hiding failed results."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

from .data import sha256


DATASETS = ("kuhar", "wisdm2019", "harth", "har70plus", "hhar")
STUDY_IDS = {
    "kuhar": ("expansion-kuhar-five-seed-clean",),
    "wisdm2019": ("expansion-wisdm2019-five-seed-clean",),
    "harth": ("expansion-harth-five-seed-clean",),
    "har70plus": ("expansion-har70plus-five-seed-clean",),
    "hhar": tuple(
        f"expansion-hhar-f{fold}-five-seed-clean" for fold in range(3)),
}
PREPARATION_IDS = {
    dataset: tuple(
        f"{dataset}_f{fold}" if dataset == "hhar" else dataset
        for fold in range(len(STUDY_IDS[dataset])))
    for dataset in DATASETS
}
VARIANTS = ("B0", "B1", "B2", "P")


def _criterion_values(summary: Mapping) -> dict[str, int]:
    criteria = summary["success_protocol"]["criteria"]
    return {str(name): int(value) for name, value in criteria.items()}


def _study_record(dataset: str, study_id: str, summary: Mapping) -> dict:
    criteria = _criterion_values(summary)
    required = int(summary["success_protocol"]["required_positive_seeds"])
    null_key = "B2 and P CIC non-NULL"
    if null_key not in criteria:
        raise ValueError(f"{study_id} has no joint CIC non-NULL criterion")
    return {
        "dataset": dataset,
        "study_id": study_id,
        "status": summary["status"],
        "seed_count": int(summary["seed_count"]),
        "test_subjects": list(summary["test_subjects"]),
        "required_positive_seeds": required,
        "criteria": criteria,
        "gate_passed": all(value >= required for value in criteria.values()),
        "joint_cic_nonnull_seeds": criteria[null_key],
        "eefp_activation_count": int(summary["eefp_activation_count"]),
        "eefp_fallback_count": int(summary["eefp_fallback_count"]),
        "variant_summary": {
            variant: {
                metric: summary["variant_summary"][variant][metric]
                for metric in (
                    "accuracy",
                    "acceptance_rate",
                    "selective_risk",
                    "mean_total_macs",
                )
            }
            for variant in VARIANTS
        },
        "subject_cluster_bootstrap": summary["subject_cluster_bootstrap"],
        "statistical_scope": (
            "Dependent-window empirical diagnostic; not an IID selective-risk "
            "certificate."),
    }


def _preparation_record(dataset: str, study_id: str) -> dict:
    index = STUDY_IDS[dataset].index(study_id)
    suffix = PREPARATION_IDS[dataset][index]
    path = Path("reports") / f"expansion_{suffix}_preparation.json"
    if not path.exists():
        raise FileNotFoundError(path)
    evidence = json.loads(path.read_text(encoding="utf-8"))
    manifest = evidence["prepared_manifest"]
    return {
        "preparation_report": str(path).replace("\\", "/"),
        "source": evidence["source"],
        "shape": manifest["shape"],
        "prepared_sha256": manifest["artifact_sha256"],
        "cross_split_block_matches": manifest["audit"][
            "cross_split_block_matches"],
        "subject_disjoint": manifest["audit"]["subject_disjoint"],
    }


def aggregate_expansion(summaries: Mapping[str, Sequence[Mapping]]) -> dict:
    """Apply the predeclared retention rule while retaining every study."""
    missing = [dataset for dataset in DATASETS if dataset not in summaries]
    if missing:
        raise ValueError(f"Missing dataset summaries: {missing}")
    dataset_records = []
    for dataset in DATASETS:
        values = list(summaries[dataset])
        expected = len(STUDY_IDS[dataset])
        if len(values) != expected:
            raise ValueError(
                f"{dataset} requires {expected} studies, received {len(values)}")
        studies = [
            _study_record(dataset, study_id, summary)
            for study_id, summary in zip(STUDY_IDS[dataset], values)
        ]
        passed = sum(study["gate_passed"] for study in studies)
        all_nonnull = all(
            study["joint_cic_nonnull_seeds"] == study["seed_count"]
            for study in studies
        )
        if dataset == "hhar":
            retained = passed >= 2 and all_nonnull
            reason = (
                f"{passed}/3 rotations pass the frozen stability gate; "
                f"all rotations 5/5 non-NULL={all_nonnull}. HHAR requires "
                "at least 2/3 passing rotations and 5/5 non-NULL in every "
                "rotation.")
        else:
            retained = passed == 1
            if retained:
                reason = "The single frozen subject split passes all criteria."
            else:
                reason = (
                    "The single frozen subject split fails at least one "
                    "predeclared stability criterion.")
        dataset_records.append({
            "dataset": dataset,
            "paper_positive_support": retained,
            "paper_decision_reason": reason,
            "passing_studies": passed,
            "study_count": len(studies),
            "studies": studies,
            "all_executed_outcomes_retained": True,
        })
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "decision_rule": (
            "Single-split datasets require their frozen 4/5-seed stability "
            "gate. HHAR requires at least two of three rotations to pass and "
            "5/5 joint B2/P CIC non-NULL in every rotation. Failed datasets "
            "remain in the evidence and supplement."),
        "har_iid_risk_guarantee": False,
        "datasets": dataset_records,
    }


def load_expansion(result_root: str | Path) -> dict:
    root = Path(result_root)
    summaries = {}
    for dataset in DATASETS:
        summaries[dataset] = []
        for study_id in STUDY_IDS[dataset]:
            path = root / study_id / "summary.json"
            if not path.exists():
                raise FileNotFoundError(path)
            summaries[dataset].append(
                json.loads(path.read_text(encoding="utf-8")))
    result = aggregate_expansion(summaries)
    for dataset in result["datasets"]:
        for study in dataset["studies"]:
            study["preparation"] = _preparation_record(
                dataset["dataset"], study["study_id"])
            study_root = root / study["study_id"]
            for name in ("summary.json", "manifest.json"):
                path = study_root / name
                if not path.exists():
                    raise FileNotFoundError(path)
                study[f"{path.stem}_sha256"] = sha256(path)
            if dataset["dataset"] == "hhar":
                fold = STUDY_IDS["hhar"].index(study["study_id"])
                log_name = f"fiveexp_hhar_f{fold}_study.log"
            else:
                log_name = f"fiveexp_{dataset['dataset']}_study.log"
            log_path = Path("reports") / log_name
            if not log_path.exists():
                raise FileNotFoundError(log_path)
            study["experiment_log"] = str(log_path).replace("\\", "/")
            study["experiment_log_sha256"] = sha256(log_path)
            tail = [
                line.strip() for line in log_path.read_text(
                    encoding="utf-8").splitlines() if line.strip()
            ][-1]
            if not tail.startswith("EXPERIMENT_EXIT_CODE="):
                raise ValueError(f"Missing exit code in {log_path}")
            exit_code = int(tail.split("=", 1)[1])
            if exit_code != 0:
                raise ValueError(f"Experiment failed in {log_path}")
            study["experiment_exit_code"] = exit_code
    return result


def _format(value, digits=4):
    if value is None:
        return "NULL"
    return f"{value:.{digits}f}"


def markdown_report(result: Mapping) -> str:
    lines = [
        "# Five-dataset expansion results",
        "",
        "All five experiments are retained, including failed and NULL outcomes. "
        "Only datasets satisfying the predeclared positive-support rule are "
        "eligible for promotion as favorable paper evidence.",
        "",
        "| Dataset | Passing splits | Keep as positive support | Reason |",
        "|---|---:|---|---|",
    ]
    for dataset in result["datasets"]:
        lines.append(
            f"| {dataset['dataset']} | {dataset['passing_studies']}/"
            f"{dataset['study_count']} | "
            f"{'YES' if dataset['paper_positive_support'] else 'NO'} | "
            f"{dataset['paper_decision_reason']} |")
    lines.extend((
        "",
        "## Frozen-gate criteria",
        "",
        "Each study requires improvement in at least four of five seeds for "
        "P-over-B2 acceptance, selective risk and MACs, accuracy no more than "
        "one percentage point below B2, and joint non-NULL B2/P CIC calibration.",
        "",
        "| Dataset | Study | Status | Acceptance | Risk | MACs | Accuracy | "
        "Joint non-NULL | EEFP active |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ))
    for dataset in result["datasets"]:
        for study in dataset["studies"]:
            criteria = study["criteria"]
            lines.append(
                f"| {study['dataset']} | {study['study_id']} | "
                f"`{study['status']}` | "
                f"{criteria['P-B2 acceptance > 0']}/5 | "
                f"{criteria['P-B2 selective risk < 0']}/5 | "
                f"{criteria['P-B2 mean MACs < 0']}/5 | "
                f"{next(value for key, value in criteria.items() if key.startswith('P-B2 accuracy'))}/5 | "
                f"{study['joint_cic_nonnull_seeds']}/5 | "
                f"{study['eefp_activation_count']}/5 |")
    lines.extend((
        "",
        "## Five-seed means",
        "",
        "| Dataset | Study | B2 accuracy | P accuracy | B2 accept | P accept | "
        "B2 risk | P risk | B2 MACs | P MACs |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ))
    for dataset in result["datasets"]:
        for study in dataset["studies"]:
            variants = study["variant_summary"]
            b2, p = variants["B2"], variants["P"]
            lines.append(
                f"| {study['dataset']} | {study['study_id']} | "
                f"{_format(b2['accuracy']['mean'])} | "
                f"{_format(p['accuracy']['mean'])} | "
                f"{_format(b2['acceptance_rate']['mean'])} | "
                f"{_format(p['acceptance_rate']['mean'])} | "
                f"{_format(b2['selective_risk']['mean'])} | "
                f"{_format(p['selective_risk']['mean'])} | "
                f"{_format(b2['mean_total_macs']['mean'], 2)} | "
                f"{_format(p['mean_total_macs']['mean'], 2)} |")
    lines.extend((
        "",
        "## Subject-cluster P-B2 effects",
        "",
        "| Dataset | Study | Metric | Mean | 95% cluster bootstrap CI |",
        "|---|---|---|---:|---:|",
    ))
    for dataset in result["datasets"]:
        for study in dataset["studies"]:
            for metric, values in study[
                    "subject_cluster_bootstrap"].items():
                lines.append(
                    f"| {study['dataset']} | {study['study_id']} | {metric} | "
                    f"{_format(values['mean'], 6)} | "
                    f"[{_format(values['ci_low'], 6)}, "
                    f"{_format(values['ci_high'], 6)}] |")
    lines.extend((
        "",
        "HAR windows overlap and remain dependent. These are empirical "
        "subject-disjoint diagnostics, not IID finite-sample risk guarantees.",
    ))
    return "\n".join(lines) + "\n"


def write_expansion_report(result: Mapping, output_root: str | Path) -> None:
    output = Path(output_root)
    output.mkdir(parents=True, exist_ok=False)
    result_path = output / "five_dataset_expansion.json"
    report_path = output / "five_dataset_expansion.md"
    table_path = output / "five_dataset_expansion.csv"
    result_path.write_text(
        json.dumps(result, indent=2) + "\n",
        encoding="utf-8", newline="\n")
    report_path.write_text(
        markdown_report(result), encoding="utf-8", newline="\n")
    with table_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow((
            "dataset", "study_id", "status", "paper_positive_support",
            "required_positive_seeds", "acceptance_positive",
            "risk_negative", "macs_negative", "accuracy_within_tolerance",
            "joint_cic_nonnull", "eefp_activation_count",
            "experiment_exit_code",
            "B2_accuracy_mean", "P_accuracy_mean",
            "B2_acceptance_mean", "P_acceptance_mean",
            "B2_risk_mean", "P_risk_mean", "B2_macs_mean", "P_macs_mean",
        ))
        for dataset in result["datasets"]:
            for study in dataset["studies"]:
                criteria = study["criteria"]
                accuracy_key = next(
                    key for key in criteria if key.startswith(
                        "P-B2 accuracy"))
                variants = study["variant_summary"]
                writer.writerow((
                    study["dataset"], study["study_id"], study["status"],
                    dataset["paper_positive_support"],
                    study["required_positive_seeds"],
                    criteria["P-B2 acceptance > 0"],
                    criteria["P-B2 selective risk < 0"],
                    criteria["P-B2 mean MACs < 0"],
                    criteria[accuracy_key],
                    study["joint_cic_nonnull_seeds"],
                    study["eefp_activation_count"],
                    study.get("experiment_exit_code"),
                    variants["B2"]["accuracy"]["mean"],
                    variants["P"]["accuracy"]["mean"],
                    variants["B2"]["acceptance_rate"]["mean"],
                    variants["P"]["acceptance_rate"]["mean"],
                    variants["B2"]["selective_risk"]["mean"],
                    variants["P"]["selective_risk"]["mean"],
                    variants["B2"]["mean_total_macs"]["mean"],
                    variants["P"]["mean_total_macs"]["mean"],
                ))
    manifest = {
        "status": "COMPLETED",
        "all_executed_outcomes_retained": True,
        "artifacts": {
            path.name: sha256(path)
            for path in (result_path, report_path, table_path)
        },
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8", newline="\n")
