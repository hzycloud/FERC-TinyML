"""Build publication-style CSV and vector table assets from verified results."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    }
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "papers" / "tables_v2"
REPORT = ROOT / "reports" / "manuscript_v2"

METHOD_ORDER = [
    "B0",
    "B1",
    "B2",
    "P-old",
    "Full",
    "P15-Control",
    "P15-A",
    "P15-B",
    "P15-C",
    "P15-Final",
]

INK = "#1F2933"
MUTED = "#667085"
RULE = "#27323A"
LIGHT_RULE = "#CBD5DF"
HEAD = "#EDF2F5"
GROUP = "#E4EEF3"
PALE_TEAL = "#E2F1EE"
PALE_BLUE = "#E7EFF7"


def _cell_lines(value) -> int:
    return max(1, len(str(value).split("\n")))


def render_table(
    stem: str,
    title: str,
    headers: list[str],
    rows: list[list[str]],
    widths: list[float],
    note: str,
    highlights: dict[str, str] | None = None,
    group_row: list[tuple[str, int, int]] | None = None,
    font_size: float = 6.6,
) -> Path:
    highlights = highlights or {}
    n_lines = sum(max(_cell_lines(c) for c in row) for row in rows)
    estimated_height = 0.70 + 0.20 * (len(rows) + 2) + 0.075 * n_lines
    if group_row:
        estimated_height += 0.16
    height = min(max(estimated_height, 1.7), 9.4)
    fig = plt.figure(figsize=(7.2, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    left, right = 0.035, 0.965
    width_total = sum(widths)
    edges = [left]
    for width in widths:
        edges.append(edges[-1] + (right - left) * width / width_total)
    centers = [(a + b) / 2 for a, b in zip(edges[:-1], edges[1:])]

    y = 0.965
    ax.text(left, y, title, ha="left", va="top", fontsize=8.2, fontweight="bold", color=INK)
    y -= 0.085

    if group_row:
        for label, start, stop in group_row:
            x0, x1 = edges[start], edges[stop + 1]
            ax.add_patch(Rectangle((x0, y - 0.060), x1 - x0, 0.060, facecolor=GROUP, edgecolor="none"))
            ax.text((x0 + x1) / 2, y - 0.030, label, ha="center", va="center", fontsize=font_size, fontweight="bold", color=INK)
        y -= 0.075

    header_height = 0.055 + 0.040 * (max(_cell_lines(h) for h in headers) - 1)
    for i, header in enumerate(headers):
        ax.text(
            centers[i],
            y - header_height / 2,
            header,
            ha="center" if i else "left",
            va="center",
            fontsize=font_size,
            fontweight="bold",
            color=INK,
            linespacing=1.08,
        )
    ax.plot([left, right], [y, y], color=RULE, lw=1.0)
    ax.plot([left, right], [y - header_height, y - header_height], color=RULE, lw=0.75)
    y -= header_height

    for row in rows:
        lines = max(_cell_lines(c) for c in row)
        rh = 0.035 + 0.035 * lines
        row_key = str(row[0])
        fill = highlights.get(row_key)
        if fill:
            ax.add_patch(Rectangle((left, y - rh), right - left, rh, facecolor=fill, edgecolor="none"))
        for i, cell in enumerate(row):
            ax.text(
                centers[i] if i else left,
                y - rh / 2,
                str(cell),
                ha="center" if i else "left",
                va="center",
                fontsize=font_size,
                fontweight="bold" if row_key in highlights else "normal",
                color=INK,
                linespacing=1.08,
            )
        y -= rh
        ax.plot([left, right], [y, y], color=LIGHT_RULE, lw=0.35)

    ax.plot([left, right], [y, y], color=RULE, lw=0.9)
    y -= 0.055
    ax.text(left, y, note, ha="left", va="top", fontsize=5.5, color=MUTED, wrap=True)

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{stem}.svg", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{stem}.png", dpi=600, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{stem}.tiff", dpi=600, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return OUT / f"{stem}.svg"


def table1():
    rows = [
        ["Conv 1", "9 × 128 → 8 × 64", "5 / 2, pad 2", "360", "8", "368", "23,040"],
        ["Exit 1", "8 → 6", "GAP + linear", "48", "6", "54", "48"],
        ["Conv 2", "8 × 64 → 16 × 32", "5 / 2, pad 2", "640", "16", "656", "20,480"],
        ["Exit 2", "16 → 6", "GAP + linear", "96", "6", "102", "96"],
        ["Conv 3", "16 × 32 → 24 × 16", "5 / 2, pad 2", "1,920", "24", "1,944", "30,720"],
        ["Exit 3", "24 → 6", "GAP + linear", "144", "24", "168", "144"],
        ["Total", "", "", "3,208", "66", "3,274", "74,528"],
    ]
    headers = ["Layer / exit", "Input → output", "Kernel / stride", "Weights", "Bias", "Parameters", "Incremental MACs"]
    pd.DataFrame(rows, columns=headers).to_csv(OUT / "Table_1_Backbone.csv", index=False)
    render_table(
        "Table_1_Backbone",
        "Table 1 | Shared INT8 multi-exit backbone",
        headers,
        rows,
        [1.0, 1.35, 1.1, 0.75, 0.6, 0.8, 0.9],
        "Parameter and MAC accounting follows the exported host model. Peak runtime allocation is reported only in the device resource table.",
        highlights={"Total": PALE_BLUE},
    )


def table2():
    rows = [
        ["Backbone train", "2, 3, 5, 9, 12, 14, 15, 22, 23", "7,835", "Train-only normalization and historical backbone"],
        ["Router fit", "8, 18", "1,885", "Routing targets; first 32 inputs for component timing"],
        ["Pilot", "7, 24", "1,710", "Unlabeled terminal quantiles and candidate grids"],
        ["Model select", "4, 11", "1,758", "Finite candidate selection"],
        ["CP calibration", "1, 21", "2,004", "Prediction-set thresholds"],
        ["CIC calibration", "6, 13", "1,649", "Final acceptance threshold for frozen policy"],
        ["Exposed test", "10, 16, 17, 19, 20", "4,698", "Frozen evaluation; not an unexposed cohort"],
    ]
    headers = ["Role", "Subjects", "Windows", "Allowed use"]
    pd.DataFrame(rows, columns=headers).to_csv(OUT / "Table_2_Protocol.csv", index=False)
    render_table(
        "Table_2_Protocol",
        "Table 2 | Subject-disjoint data roles",
        headers,
        rows,
        [1.2, 1.9, 0.75, 2.35],
        "Roles are disjoint by subject. Within-role overlapping windows remain temporally dependent; the zero exact-block-match check is not an IID certificate.",
        highlights={"Exposed test": PALE_TEAL},
    )


def table3():
    rows = [
        ["B0", "Frozen base route", "Historical router", "All labels", "No"],
        ["B1", "Historical EEFP-inspired", "Binary tanh correction", "All labels", "No"],
        ["B2", "Frozen base route", "Historical router + CIC", "Frozen CIC", "No"],
        ["P-old", "Historical EEFP-inspired", "Binary tanh + CIC", "Frozen CIC", "No"],
        ["Full", "Final exit", "Skip early heads", "All labels", "No"],
        ["P15-Control", "Finite benefit", "Accuracy target; MAC", "Recalibrated CIC", "Yes"],
        ["P15-A", "Finite benefit", "Accuracy target; MCU", "Recalibrated CIC", "Yes"],
        ["P15-B", "Finite benefit", "Acceptance utility; MAC", "Recalibrated CIC", "Yes"],
        ["P15-C", "Finite benefit", "Acceptance utility; MCU", "Recalibrated CIC", "Yes"],
        ["P15-Final", "Finite benefit + conservative", "Utility; MCU; B2 depth", "Recalibrated CIC", "Yes"],
    ]
    headers = ["Method", "Routing family", "Objective / cost", "Terminal gate", "P15 searched"]
    pd.DataFrame(rows, columns=headers).to_csv(OUT / "Table_3_Methods.csv", index=False)
    render_table(
        "Table_3_Methods",
        "Table 3 | Compared policies and matching protocol",
        headers,
        rows,
        [0.95, 1.35, 1.6, 1.1, 0.75],
        "P-old is preserved as a frozen engineering reference. P15 labels denote a finite, prospectively frozen adaptation; they do not claim replication of the original EEFP architecture.",
        highlights={"B2": PALE_BLUE, "P15-Final": PALE_TEAL},
    )


def table4():
    rows = [
        ["Backbone", "FP32 / QAT epochs", "12 / 6", "Train"],
        ["Backbone", "Batch; learning rate", "128; 0.003 → 0.0005", "Fixed"],
        ["Quantization", "Weight / activation", "qint8 / quint8", "Train"],
        ["Routing", "Ridge penalty rho", "{0.1, 1.0}", "Router-fit"],
        ["Cost", "Lambda", "{0, 0.05}", "Pilot / select"],
        ["Conservative", "Margin m", "{0.02, 0.05}", "Pilot / select"],
        ["Search size", "Candidates per seed", "24", "Pre-registered"],
        ["Seeds", "Model repetitions", "42, 43, 44, 45, 46", "Fixed subjects"],
        ["CIC", "Epsilon; delta", "0.10; 0.05", "CIC-cal"],
        ["Candidate grid", "Source", "Pilot quantiles", "Pilot"],
    ]
    headers = ["Component", "Parameter", "Value", "Selection role"]
    pd.DataFrame(rows, columns=headers).to_csv(OUT / "Table_4_Hyperparameters.csv", index=False)
    render_table(
        "Table_4_Hyperparameters",
        "Table 4 | Training, calibration and selection settings",
        headers,
        rows,
        [1.0, 1.55, 1.65, 1.1],
        "The P15 grid was finite and frozen before new experiments. Seeds are repeated models on the same fixed subjects, not independent populations.",
    )


def aggregate_software():
    d = pd.read_csv(ROOT / "reports" / "p15" / "software_metrics.csv")
    g = d.groupby("method", as_index=False).agg(
        acceptance=("acceptance", "mean"),
        risk=("risk", "mean"),
        correct_acceptance=("correct_acceptance", "mean"),
        mean_cycles=("mean_cycles_estimated", "mean"),
        p95_cycles=("p95_cycles_estimated", "mean"),
        null_count=("cic_null", "sum"),
    )
    g["method"] = pd.Categorical(g["method"], METHOD_ORDER, ordered=True)
    return d, g.sort_values("method")


def table5():
    _, g = aggregate_software()
    dev = pd.read_csv(ROOT / "reports" / "p15" / "device_metrics.csv").set_index("method")
    rows = []
    for method in METHOD_ORDER:
        sw = g[g.method == method].iloc[0]
        dv = dev.loc[method]
        if method == "Full":
            sw_cycle = "N/M"
            sw_p95 = "N/M"
            null = "N/A"
        else:
            sw_cycle = f"{sw.mean_cycles / 1e6:.3f} M"
            sw_p95 = f"{sw.p95_cycles / 1e6:.3f} M"
            null = int(sw.null_count)
        rows.append(
            [
                method,
                f"{sw.acceptance * 100:.2f}",
                f"{sw.risk * 100:.2f}",
                f"{sw.correct_acceptance * 100:.2f}",
                sw_cycle,
                sw_p95,
                str(null),
                f"{dv.risk * 100:.2f}",
                f"{dv.correct_acceptance * 100:.2f}",
                f"{dv.mean_cycles / 1e6:.3f}",
                f"{dv.p95_cycles / 1e6:.3f}",
            ]
        )
    headers = [
        "Method",
        "AR %",
        "SR %",
        "CA %",
        "Est. mean",
        "Est. p95",
        "NULL/5",
        "Dev. SR %",
        "Dev. CA %",
        "Dev. mean",
        "Dev. p95",
    ]
    pd.DataFrame(rows, columns=headers).to_csv(OUT / "Table_5_Main_Results.csv", index=False)
    render_table(
        "Table_5_Main_Results",
        "Table 5 | Software and real-device operating points",
        headers,
        rows,
        [0.95, 0.58, 0.58, 0.58, 0.82, 0.76, 0.62, 0.74, 0.74, 0.74, 0.74],
        "Software columns: arithmetic mean of five fixed-subject seeds; cycle estimates use one profile. Device columns: seed 42 Q15 replay on one STM32F103C8T6. Cycles are millions; N/M = not measured. Protocols are not pooled.",
        highlights={"B2": PALE_BLUE, "P15-Final": PALE_TEAL},
        group_row=[("Software: five-seed mean", 1, 6), ("Device: seed 42 STM32", 7, 10)],
        font_size=6.0,
    )


def table6():
    d, _ = aggregate_software()
    b2 = d[d.method == "B2"].set_index("seed")
    fin = d[d.method == "P15-Final"].set_index("seed")
    rows = []
    for seed in sorted(d.seed.unique()):
        rows.append(
            [
                str(seed),
                f"{b2.loc[seed, 'risk'] * 100:.2f}",
                f"{fin.loc[seed, 'risk'] * 100:.2f}",
                f"{(fin.loc[seed, 'risk'] - b2.loc[seed, 'risk']) * 100:+.2f}",
                f"{b2.loc[seed, 'correct_acceptance'] * 100:.2f}",
                f"{fin.loc[seed, 'correct_acceptance'] * 100:.2f}",
                f"{(fin.loc[seed, 'correct_acceptance'] - b2.loc[seed, 'correct_acceptance']) * 100:+.2f}",
                f"{(fin.loc[seed, 'mean_cycles_estimated'] / b2.loc[seed, 'mean_cycles_estimated'] - 1) * 100:+.2f}",
            ]
        )
    rows.append(
        [
            "Mean",
            f"{b2.risk.mean() * 100:.2f}",
            f"{fin.risk.mean() * 100:.2f}",
            f"{(fin.risk.mean() - b2.risk.mean()) * 100:+.2f}",
            f"{b2.correct_acceptance.mean() * 100:.2f}",
            f"{fin.correct_acceptance.mean() * 100:.2f}",
            f"{(fin.correct_acceptance.mean() - b2.correct_acceptance.mean()) * 100:+.2f}",
            f"{(fin.mean_cycles_estimated.mean() / b2.mean_cycles_estimated.mean() - 1) * 100:+.2f}",
        ]
    )
    headers = ["Seed", "B2 SR %", "Final SR %", "Δ SR pp", "B2 CA %", "Final CA %", "Δ CA pp", "Δ cycle %"]
    pd.DataFrame(rows, columns=headers).to_csv(OUT / "Table_6_Seed_Stability.csv", index=False)
    render_table(
        "Table_6_Seed_Stability",
        "Table 6 | Paired seed stability of P15-Final versus B2",
        headers,
        rows,
        [0.65, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8],
        "Δ = P15-Final − B2. Positive Δ CA and negative Δ SR are favourable; cycle estimates are not device measurements. No significance test is implied.",
        highlights={"Mean": PALE_TEAL},
    )


def table7():
    dev = pd.read_csv(ROOT / "reports" / "p15" / "device_metrics.csv").set_index("method")
    rows = []
    for method in METHOD_ORDER:
        row = dev.loc[method]
        exits = json.loads(row.exit_counts) if isinstance(row.exit_counts, str) else row.exit_counts
        depth = sum((i + 1) * count for i, count in enumerate(exits)) / sum(exits)
        rows.append(
            [
                method,
                f"{row.mean_cycles:.2f}",
                f"{row.p95_cycles:.2f}",
                f"{depth:.4f}",
                "/".join(str(v) for v in exits),
                f"{row.acceptance * 100:.2f}",
                f"{row.risk * 100:.2f}",
                "NOT_MEASURED",
            ]
        )
    headers = ["Method", "Mean cycles", "p95 cycles", "Mean depth", "Exit 1/2/3", "AR %", "SR %", "Energy"]
    pd.DataFrame(rows, columns=headers).to_csv(OUT / "Table_7_MCU_Runtime.csv", index=False)
    render_table(
        "Table_7_MCU_Runtime",
        "Table 7 | Real MCU runtime and usage",
        headers,
        rows,
        [0.95, 0.95, 0.95, 0.78, 1.05, 0.62, 0.62, 0.9],
        "Shared diagnostic firmware: 10,914 B Flash; 15,320 B static SRAM; 404 B observed stack; 2,048 B reserved. The shared ten-mode image is not a single-policy production minimum. Energy is not measured.",
        highlights={"B2": PALE_BLUE, "P15-Final": PALE_TEAL},
        font_size=6.2,
    )


def table8():
    paths = {
        "KU-HAR": ROOT / "results" / "expansion-kuhar-five-seed-clean" / "summary.json",
        "WISDM-2019": ROOT / "results" / "expansion-wisdm2019-five-seed-clean" / "summary.json",
        "HARTH": ROOT / "results" / "expansion-harth-five-seed-clean" / "summary.json",
        "HAR70+": ROOT / "results" / "expansion-har70plus-five-seed-clean" / "summary.json",
        "HHAR-F0": ROOT / "results" / "expansion-hhar-f0-five-seed-clean" / "summary.json",
        "HHAR-F1": ROOT / "results" / "expansion-hhar-f1-five-seed-clean" / "summary.json",
        "HHAR-F2": ROOT / "results" / "expansion-hhar-f2-five-seed-clean" / "summary.json",
    }
    rows = []
    for dataset, path in paths.items():
        data = json.loads(path.read_text(encoding="utf-8"))
        crit = data["success_protocol"]["criteria"]
        rows.append(
            [
                dataset,
                str(crit["P-B2 acceptance > 0"]),
                str(crit["P-B2 selective risk < 0"]),
                str(crit["P-B2 mean MACs < 0"]),
                str(crit["P-B2 accuracy >= -0.01"]),
                str(crit["B2 and P CIC non-NULL"]),
                "Fail",
            ]
        )
    headers = ["Dataset", "AR↑", "SR↓", "MAC↓", "Acc tolerance", "Joint non-NULL", "Gate"]
    pd.DataFrame(rows, columns=headers).to_csv(OUT / "Table_S1_Cross_Dataset.csv", index=False)
    render_table(
        "Table_S1_Cross_Dataset",
        "Supplementary Table 1 | Cross-dataset support audit",
        headers,
        rows,
        [1.25, 0.55, 0.55, 0.55, 0.9, 1.0, 0.8],
        "Cell values are positive seeds out of five. HHAR-F0/F1/F2 are subject rotations and are not three independent datasets. No row passed the four-of-five joint support gate.",
        highlights={},
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    table1()
    table2()
    table3()
    table4()
    table5()
    table6()
    table7()
    table8()
    manifest = {
        "backend": "python/matplotlib",
        "style": "horizontal-rule academic tables with grouped headers, 6-7 pt text, source CSV",
        "files": sorted(p.name for p in OUT.iterdir()),
    }
    (REPORT / "table_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Rendered 8 table assets to {OUT}")


if __name__ == "__main__":
    main()
