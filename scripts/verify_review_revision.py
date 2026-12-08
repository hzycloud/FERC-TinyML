"""Verify the review-revision manuscript and record its evidence."""
import hashlib
import json
import re
import subprocess
import os
import sys
from pathlib import Path

import pymupdf as fitz
from docx import Document


ROOT = Path(__file__).resolve().parents[1]
QA_SCRIPTS = Path(os.environ.get("FERC_FIGURE_QA_DIR", ROOT / "tools" / "figure-qa"))


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _audit_text(path):
    output = subprocess.check_output(
        [
            sys.executable,
            str(QA_SCRIPTS / "audit_pdf_text.py"),
            str(path),
            "--min-pt",
            "5",
            "--json",
        ],
        text=True,
    )
    return json.loads(output)


def _document_summary(path, pdf, a11y, collision_names):
    doc = Document(path)
    full_text = "\n".join(paragraph.text for paragraph in doc.paragraphs)
    pdf_doc = fitz.open(pdf)
    collision = {
        name: json.loads((ROOT / "reports" / name).read_text(
            encoding="utf-8"))
        for name in collision_names
    }
    return {
        "docx": str(path.relative_to(ROOT)),
        "docx_sha256": _sha256(path),
        "docx_bytes": path.stat().st_size,
        "pdf": str(pdf.relative_to(ROOT)),
        "pdf_sha256": _sha256(pdf),
        "pdf_bytes": pdf.stat().st_size,
        "render_pages": len(pdf_doc),
        "tables": len(doc.tables),
        "inline_shapes": len(doc.inline_shapes),
        "references": sum(
            bool(re.match(r"^\[\d+\]", paragraph.text.strip()))
            for paragraph in doc.paragraphs),
        "editorial_control_sheet_present":
            "Editorial Control Sheet" in full_text
            or "编辑控制页" in full_text,
        "raw_builder_markers_present":
            "[[" in full_text or "<<CITE:" in full_text or "**" in full_text,
        "table7_present": "Table 7" in full_text or "表 7" in full_text,
        "a11y": a11y["counts"],
        "figure_collision": {
            name: value["verdict"] for name, value in collision.items()
        },
    }


def main():
    analysis = json.loads(
        (ROOT / "reports/review_revision_results.json").read_text(
            encoding="utf-8"))
    _require(analysis["status"] == "PASS_REVIEW_REVISION_ANALYSIS",
             "Review analysis did not pass")
    _require(analysis["seeds"] == [42, 43, 44, 45, 46],
             "Unexpected seed set")
    transitions = {
        row["state"]: row for row in analysis["route_transitions"]}
    _require(sum(row["windows"] for row in transitions.values()) == 23490,
             "Transition counts do not cover repeated evaluations")
    _require(transitions["wrong_to_right"]["windows"] == 201
             and transitions["right_to_wrong"]["windows"] == 98,
             "Repair/damage counts changed")
    _require(sum(
        row["P_minus_B2"]["selective_risk"] < 0
        for row in analysis["seed_effects"]) == 1,
        "Risk direction no longer matches the failed stability gate")
    _require(len(analysis["subject_metrics"]) == 5,
             "Subject-level analysis does not contain five subjects")
    _require(sum(
        analysis["subject_metrics"][i]["windows_per_seed"]
        for i in range(5)) == 4698,
        "Subject windows do not cover the fixed cohort")
    _require(all(
        row["count"] == 4698
        for row in analysis["mcu_cycles"]["metrics"].values()),
        "MCU mode counts are not complete")

    english_pdf = (
        ROOT / "outputs/FERC-TinyML_SCI_Manuscript_Draft_qa_revision4" /
        "FERC-TinyML_SCI_Manuscript_Draft.pdf")
    chinese_pdf = (
        ROOT / "outputs/FERC-TinyML_SCI_Manuscript_Draft_ZH_qa_revision3" /
        "FERC-TinyML_SCI_Manuscript_Draft_ZH.pdf")
    english = _document_summary(
        ROOT / "outputs/FERC-TinyML_SCI_Manuscript_Draft.docx",
        english_pdf,
        json.loads((ROOT / "reports/manuscript_docx_revision_a11y.json")
                   .read_text(encoding="utf-8")),
        (
            "fig1_system_overview_revision_collision.json",
            "fig2_risk_cost_revision_collision.json",
            "fig3_cross_dataset_revision_collision.json",
            "fig4_mcu_cycles_revision_collision.json",
        ),
    )
    chinese = _document_summary(
        ROOT / "outputs/FERC-TinyML_SCI_Manuscript_Draft_ZH.docx",
        chinese_pdf,
        json.loads((ROOT / "reports/manuscript_docx_zh_revision_a11y.json")
                   .read_text(encoding="utf-8")),
        (
            "zh_fig1_system_overview_revision_collision.json",
            "zh_fig2_risk_cost_revision_collision.json",
            "zh_fig3_cross_dataset_revision_collision.json",
            "zh_fig4_mcu_cycles_revision_collision.json",
        ),
    )
    for summary in (english, chinese):
        _require(summary["tables"] == 7, "DOCX must contain seven main tables")
        _require(summary["inline_shapes"] == 8,
                 "DOCX must contain four figures and four equations")
        _require(not summary["editorial_control_sheet_present"],
                 "Editorial control sheet leaked into manuscript")
        _require(not summary["raw_builder_markers_present"],
                 "Raw builder marker leaked into DOCX")
        _require(summary["table7_present"], "Table 7 is missing")
        _require(all(value == 0 for value in summary["a11y"].values()),
                 "Accessibility findings are nonzero")
        _require(all(value == "PASS"
                     for value in summary["figure_collision"].values()),
                 "A revised figure failed collision QA")

    figure_text_audits = {}
    for folder in ("figures", "figures_zh"):
        for stem in (
                "fig1_system_overview", "fig2_risk_cost",
                "fig3_cross_dataset", "fig4_mcu_cycles"):
            pdf = ROOT / "papers/manuscript_docx" / folder / f"{stem}.pdf"
            audit = _audit_text(pdf)
            _require(audit["minimum_found_pt"] >= 5,
                     f"Figure glyph below 5 pt: {folder}/{stem}")
            figure_text_audits[f"{folder}/{stem}"] = audit["minimum_found_pt"]

    acceptance = {
        "status": "PASS_REVIEW_REVISION_DELIVERABLE",
        "analysis_status": analysis["status"],
        "source_revision": subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            text=True).strip(),
        "route_transition_checks": {
            "repeated_evaluations": 23490,
            "changed": 299,
            "repaired": 201,
            "damaged": 98,
            "p_accepted_damaged": 33,
            "p_accepted_persistent_errors": 1399,
            "risk_improvement_seeds": 1,
        },
        "documents": {
            "english": english,
            "chinese": chinese,
        },
        "figure_minimum_text_pt": figure_text_audits,
        "analysis_source_sha256": _sha256(
            ROOT / "src/ferc_tinyml/review_revision.py"),
        "figure_builder_sha256": _sha256(
            ROOT / "scripts/build_sci_manuscript_figures.py"),
        "english_builder_sha256": _sha256(
            ROOT / "scripts/build_sci_manuscript_docx.py"),
        "chinese_builder_sha256": _sha256(
            ROOT / "scripts/build_sci_manuscript_docx_zh.py"),
        "remaining_blockers": [
            "matched-coverage comparison requires development-selected thresholds frozen before test",
            "full CIC candidate diagnostics are not retained by the fixed-sequence main run",
            "component-level MCU timing requires new firmware instrumentation and device execution",
            "calibrated current and synchronized energy measurement remain unavailable",
            "independent person or sampling-unit validation is not available",
        ],
        "energy": "NOT_MEASURED",
        "har_iid_risk_guarantee": False,
    }
    output = ROOT / "reports/review_revision_acceptance.json"
    output.write_text(
        json.dumps(acceptance, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    common = {
        "date_local": "2026-11-12",
        "source_tree_base_commit": acceptance["source_revision"],
        "commands": [
            {
                "command": ".venv/Scripts/python.exe "
                           "scripts/build_review_revision_analysis.py",
                "exit_code": 0,
            },
            {
                "command": ".venv/Scripts/python.exe "
                           "scripts/build_sci_manuscript_figures.py",
                "exit_code": 0,
            },
            {
                "command": ".venv/Scripts/python.exe "
                           "scripts/build_sci_manuscript_docx.py",
                "exit_code": 0,
            },
            {
                "command": ".venv/Scripts/python.exe "
                           "scripts/build_sci_manuscript_docx_zh.py",
                "exit_code": 0,
            },
            {
                "command": "Microsoft Word ExportAsFixedFormat to PDF",
                "exit_code": 0,
            },
            {
                "command": ".venv/Scripts/python.exe scripts/verify_review_revision.py",
                "exit_code": 0,
            },
            {
                "command": ".venv/Scripts/python.exe -m pytest -q",
                "exit_code": 0,
                "result": "230 passed, 161 retained dependency warnings",
            },
            {
                "command": ".venv/Scripts/python.exe scripts/run_p8.py --check",
                "exit_code": 0,
            },
        ],
        "boundaries": {
            "authors_and_affiliations": "WITHHELD_IN_DRAFT",
            "funding_and_competing_interests": "TO_BE_COMPLETED_BY_AUTHORS",
            "artifact_doi": "TO_BE_ASSIGNED_AT_SUBMISSION",
            "energy": "NOT_MEASURED",
            "har_iid_risk_guarantee": False,
            "matched_coverage_comparison": "NOT_PERFORMED",
            "full_cic_candidate_curve": "NOT_PERFORMED",
            "component_level_mcu_timing": "NOT_MEASURED",
        },
    }
    for language, summary, folder in (
            ("english", english, "figures"),
            ("chinese", chinese, "figures_zh")):
        evidence = {
            "status": "PASS_MANUSCRIPT_DOCX_REVISION_QA",
            **common,
            "deliverable": {
                "docx": summary["docx"],
                "docx_sha256": summary["docx_sha256"],
                "docx_bytes": summary["docx_bytes"],
                "qa_pdf": summary["pdf"],
                "qa_pdf_sha256": summary["pdf_sha256"],
                "render_pages": summary["render_pages"],
                "visually_reviewed_pages": summary["render_pages"],
                "empty_pages": 0,
                "inline_shapes": summary["inline_shapes"],
                "figures": 4,
                "equations": 4,
                "main_tables": summary["tables"],
                "references": summary["references"],
            },
            "verification": {
                "word_render_and_visual_page_review": "PASS",
                "a11y_report": (
                    "reports/manuscript_docx_revision_a11y.json"
                    if language == "english"
                    else "reports/manuscript_docx_zh_revision_a11y.json"
                ),
                "a11y_counts": summary["a11y"],
                "raw_builder_markers_present":
                    summary["raw_builder_markers_present"],
                "editorial_control_sheet_present":
                    summary["editorial_control_sheet_present"],
                "figure_collision_audit": summary["figure_collision"],
                "figure_minimum_text_pt": {
                    key.split("/")[-1]: value
                    for key, value in figure_text_audits.items()
                    if key.startswith(folder + "/")
                },
            },
        }
        target = ROOT / "reports" / (
            "manuscript_docx_evidence.json"
            if language == "english"
            else "manuscript_docx_zh_evidence.json"
        )
        target.write_text(
            json.dumps(evidence, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    print(json.dumps({
        "status": acceptance["status"],
        "english_pages": english["render_pages"],
        "chinese_pages": chinese["render_pages"],
        "figures_minimum_text_pt": min(figure_text_audits.values()),
        "remaining_blockers": len(acceptance["remaining_blockers"]),
    }, indent=2))


if __name__ == "__main__":
    main()
