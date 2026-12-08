"""Build publication figures for the FERC-TinyML SCI manuscript draft."""
from pathlib import Path
import csv
import json
import os
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

FIGURE_LANGUAGE = os.environ.get("MANUSCRIPT_FIGURE_LANGUAGE", "en").lower()
if FIGURE_LANGUAGE not in {"en", "zh"}:
    raise ValueError("MANUSCRIPT_FIGURE_LANGUAGE must be en or zh")

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = (
    ['Microsoft YaHei', 'SimHei', 'Arial', 'DejaVu Sans']
    if FIGURE_LANGUAGE == 'zh'
    else ['Arial', 'DejaVu Sans', 'Liberation Sans']
)
mpl.rcParams.update({
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 7,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": .8,
    "legend.frameon": False,
})

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "papers" / "manuscript_docx" / (
    "figures_zh" if FIGURE_LANGUAGE == "zh" else "figures")
SOURCE = ROOT / "papers" / "manuscript_docx" / (
    "source_data_zh" if FIGURE_LANGUAGE == "zh" else "source_data")
AUDIT_SCRIPTS = Path(os.environ.get("FERC_FIGURE_QA_DIR", ROOT / "tools" / "figure-qa"))
sys.path.insert(0, str(AUDIT_SCRIPTS))
from audit_panel_alignment import require_matplotlib_panel_alignment


def label(english, chinese):
    return chinese if FIGURE_LANGUAGE == "zh" else english


def normalize_text_output(path):
    text = path.read_text(encoding="utf-8")
    normalized = "\n".join(line.rstrip() for line in text.splitlines()) + "\n"
    path.write_text(normalized, encoding="utf-8", newline="\n")


def save_figure(fig, stem):
    OUT.mkdir(parents=True, exist_ok=True)
    require_matplotlib_panel_alignment(
        fig,
        json_out=str(OUT / f"{stem}.alignment-layout.json"),
        overlay_svg=str(OUT / f"{stem}.alignment.svg"),
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        strict=True,
    )
    normalize_text_output(OUT / f"{stem}.alignment-layout.json")
    normalize_text_output(OUT / f"{stem}.alignment.svg")
    fig.savefig(OUT / f"{stem}.svg", bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.tiff", dpi=600, bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.png", dpi=600, bbox_inches="tight")
    normalize_text_output(OUT / f"{stem}.svg")


def add_box(ax, xy, width, height, title, detail, color):
    x, y = xy
    patch = FancyBboxPatch(
        (x, y), width, height,
        boxstyle="round,pad=0.012,rounding_size=0.025",
        linewidth=.8, edgecolor="#4D4D4D", facecolor=color,
    )
    ax.add_patch(patch)
    ax.text(x + width / 2, y + height * .64, title,
            ha="center", va="center", fontsize=7.2, fontweight="bold")
    ax.text(x + width / 2, y + height * .30, detail,
            ha="center", va="center", fontsize=6.1, color="#333333")


def arrow(ax, start, end):
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=8,
        linewidth=.8, color="#4D4D4D"))


def build_figure_1():
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    blue = "#DCE9F5"
    lilac = "#E8E2F1"
    peach = "#F4E1D5"
    green = "#DDEDDD"
    gray = "#ECECEC"
    boxes = [
        ((.015, .58), .13, .20,
         label("Sensor window", "传感器窗口"),
         label("9 x 128", "9 × 128"), gray),
        ((.175, .58), .16, .20,
         label("INT8 backbone", "INT8 骨干"),
         label("3 shared exits", "三个共享出口"), blue),
        ((.365, .58), .14, .20,
         label("Evidence heads", "证据头"),
         label("Dirichlet + CP", "Dirichlet + CP"), lilac),
        ((.535, .58), .15, .20,
         label("Failure-aware", "失败感知"),
         label("continue/stop", "继续/停止"), peach),
        ((.715, .58), .12, .20,
         label("Terminal risk", "终端风险"),
         label("frozen score", "冻结评分"), lilac),
        ((.865, .58), .12, .20,
         label("CIC gate", "CIC 门控"),
         label("accept / abstain", "接受/拒识"), green),
    ]
    for args in boxes:
        add_box(ax, *args)
    for left, right in zip(boxes[:-1], boxes[1:]):
        arrow(ax,
              (left[0][0] + left[1], left[0][1] + left[2] / 2),
              (right[0][0], right[0][1] + right[2] / 2))
    lane = [
        (.035, label("Train", "训练"), label("backbone", "骨干")),
        (.205, label("Router-fit", "路由拟合"), label("corrector", "修正器")),
        (.375, "Pilot", label("candidate grid", "候选网格")),
        (.545, label("Model-select", "模型选择"), label("route policy", "路径策略")),
        (.715, label("CP / CIC cal", "CP/CIC 校准"), label("independent", "独立样本")),
        (.885, label("Final test", "最终测试"), label("frozen", "冻结")),
    ]
    for x, title, detail in lane:
        add_box(ax, (x, .15), .12, .16, title, detail, "#F7F7F7")
    ax.plot([.10, .945], [.43, .43], color="#767676", linewidth=.8)
    arrow(ax, (.10, .31), (.10, .43))
    arrow(ax, (.80, .43), (.80, .58))
    ax.text(.515, .47,
            label("subject-disjoint calibration and freeze sequence",
                  "主体隔离的校准与冻结顺序"),
            ha="center", va="bottom", fontsize=6.4, color="#4D4D4D")
    ax.text(.935, .90, label("Application output", "应用输出"),
            ha="right", va="center",
            fontsize=6.4, color="#4D4D4D", fontweight="bold")
    ax.text(.935, .86, label("label or abstention", "标签或拒识"),
            ha="right", va="center",
            fontsize=6.1, color="#4D4D4D")
    fig.tight_layout(pad=.2)
    save_figure(fig, "fig1_system_overview")
    plt.close(fig)


def load_means():
    ext = json.loads(
        (ROOT / "results" / "external-comparison-motionsense" / "summary.json")
        .read_text(encoding="utf-8"))
    internal = json.loads(
        (ROOT / "results" / "m5-motionsense-five-seed" / "summary.json")
        .read_text(encoding="utf-8"))
    full = json.loads(
        (ROOT / "reports" / "final_only_comparison.json")
        .read_text(encoding="utf-8"))
    methods = {}
    for name in ("B0", "B1", "B2", "P"):
        row = internal["variant_summary"][name]
        methods[name] = {
            "group": "Internal",
            "risk": row["selective_risk"]["mean"],
            "macs": row["mean_total_macs"]["mean"],
            "acceptance": row["acceptance_rate"]["mean"],
        }
    row = full["variant_means"]["full"]
    methods[label("Full", "完整")] = {
        "group": "Internal",
        "risk": row["selective_risk"],
        "macs": row["mean_accounted_macs"],
        "acceptance": row["acceptance_rate"],
    }
    display_en = {
        "branchynet": "BranchyNet",
        "selectivenet_adaptation": "SelectiveNet",
        "laplace_redux_adaptation": "Laplace",
        "eefp_correction": "EEFP",
        "sgr": "SGR",
    }
    display_zh = {
        "branchynet": "BranchyNet",
        "selectivenet_adaptation": "SelectiveNet",
        "laplace_redux_adaptation": "Laplace",
        "eefp_correction": "EEFP",
        "sgr": "SGR",
    }
    display = display_zh if FIGURE_LANGUAGE == "zh" else display_en
    for key, method_label in display.items():
        row = ext["variant_means"][key]
        methods[method_label] = {
            "group": "External",
            "risk": row["selective_risk_mean_nonnull"],
            "macs": row["mean_total_macs"],
            "acceptance": row["acceptance_rate"],
        }
    return methods


def build_figure_2():
    methods = load_means()
    review = json.loads(
        (SOURCE / "review_revision.json").read_text(encoding="utf-8"))
    source_dir = SOURCE
    source_dir.mkdir(parents=True, exist_ok=True)
    with (source_dir / "fig2_method_means.csv").open(
            "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["method", "group", "risk", "macs", "acceptance"],
            lineterminator="\n")
        writer.writeheader()
        for method, values in methods.items():
            writer.writerow({"method": method, **values})
    fig, (ax, coverage_ax) = plt.subplots(
        1, 2, figsize=(7.2, 3.95), gridspec_kw={"width_ratios": [1.08, 1]})
    colors = {"Internal": "#8FA9C4", "External": "#8FBD9C", "Proposed": "#D96B62"}
    handles = []
    legend_labels = []
    for name, values in methods.items():
        group = "Proposed" if name == "P" else values["group"]
        marker = "*" if name == "P" else "o"
        size = 135 if name == "P" else 42
        point = ax.scatter(
            values["macs"], values["risk"], s=size, marker=marker,
            color=colors[group], edgecolor="#333333", linewidth=.45,
            zorder=3)
        handles.append(point)
        legend_labels.append(name)
    ax.set_xlabel(label(
        "Mean analytical multiply-accumulate operations",
        "平均解析乘加运算次数"))
    ax.set_ylabel(label("Empirical selective risk", "经验选择性风险"))
    ax.set_xlim(24000, 79000)
    ax.set_ylim(.04, .20)
    ax.grid(alpha=.22, linewidth=.6)
    ax.set_title("A", loc="left", fontsize=8, fontweight="bold")

    coverage = np.asarray(review["risk_coverage"]["coverage"])
    curve_colors = {"B2": "#D2A35D", "P": "#C95D57"}
    for variant in ("B2", "P"):
        result = review["risk_coverage"]["policies"][variant]
        risk = np.asarray(result["risk"])
        coverage_ax.plot(
            coverage, risk, color=curve_colors[variant], linewidth=1.3,
            label=variant)
    coverage_ax.set_xlim(.10, 1.0)
    coverage_ax.set_ylim(0, .23)
    coverage_ax.set_xlabel(label(
        "Acceptance coverage", "接受覆盖率"))
    coverage_ax.set_ylabel(label(
        "Post-hoc empirical risk", "事后经验风险"), labelpad=12)
    coverage_ax.yaxis.set_label_coords(-.17, .5)
    coverage_ax.tick_params(axis="x", pad=10)
    coverage_ax.grid(axis="y", alpha=.22, linewidth=.6)
    coverage_ax.set_title("B", loc="left", fontsize=8, fontweight="bold")
    coverage_ax.legend(loc="upper right", fontsize=6.2)

    fig.tight_layout(pad=.35, w_pad=1.8)
    fig.subplots_adjust(right=.80, wspace=.36)
    fig.legend(
        handles, legend_labels, loc="center left", bbox_to_anchor=(.81, .5),
        fontsize=5.9, labelspacing=.38, handlelength=1.0, borderaxespad=0,
    )
    save_figure(fig, "fig2_risk_cost")
    plt.close(fig)


def build_figure_3():
    source = ROOT / "reports" / "p6_summary.csv"
    summaries = {}
    with source.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if float(row["risk_level"]) != .1:
                continue
            summaries[(row["dataset"], row["variant"])] = row
    datasets = ["uci_har", "wisdm"]
    variants = ["B0", "B1", "B2", "P"]
    display = {"B0": "B0", "B1": "B1", "B2": "B2", "P": "P"}
    values = {
        v: [float(summaries[(d, v)]["acceptance_mean"]) for d in datasets]
        for v in variants
    }
    source_dir = SOURCE
    source_dir.mkdir(parents=True, exist_ok=True)
    with (source_dir / "fig3_cross_dataset.csv").open(
            "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["dataset", *variants])
        for index, dataset in enumerate(datasets):
            writer.writerow([dataset, *[values[v][index] for v in variants]])
    fig, ax = plt.subplots(figsize=(7.2, 3.65))
    positions = np.arange(len(datasets))
    width = .18
    palette = ["#9AA9B8", "#7197C5", "#D2A35D", "#C95D57"]
    for index, variant in enumerate(variants):
        bars = ax.bar(
            positions + (index - 1.5) * width, values[variant], width,
            label=display[variant], color=palette[index],
            edgecolor="#333333", linewidth=.4)
        for bar, dataset in zip(bars, datasets):
            null_rate = float(summaries[(dataset, variant)]["null_rate"])
            text = "NULL" if null_rate == 1. else f"{bar.get_height():.2f}"
            if variant in ("B2", "P"):
                text += f"\nNULL {null_rate:.0f}/5"
            ax.text(bar.get_x() + bar.get_width() / 2,
                    max(bar.get_height(), .02) + .025,
                    text, ha="center", va="bottom", fontsize=5.8)
    ax.set_xticks(positions, ["UCI-HAR", "WISDM"])
    ax.set_ylabel(label("Mean acceptance rate", "平均接受率"))
    ax.set_ylim(0, 1.08)
    ax.legend(ncol=4, loc="upper center", fontsize=6.5)
    ax.grid(False)
    fig.tight_layout(pad=.3)
    save_figure(fig, "fig3_cross_dataset")
    plt.close(fig)


def build_figure_4():
    review = json.loads(
        (SOURCE / "review_revision.json").read_text(encoding="utf-8"))
    order = ["B0", "B1", "B2", "P", "full"]
    display = ["B0", "B1", "B2", "P", label("Full", "完整")]
    summary = review["mcu_cycles"]
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    colors = ["#9AA9B8", "#7197C5", "#D2A35D", "#C95D57", "#555555"]
    stats = []
    p95 = []
    means = []
    for mode in order:
        row = summary["metrics"][mode]
        quantiles = summary["quantiles"][mode]
        stats.append({
            "label": display[order.index(mode)],
            "whislo": quantiles["5"] / 1e6,
            "q1": quantiles["25"] / 1e6,
            "med": quantiles["50"] / 1e6,
            "q3": quantiles["75"] / 1e6,
            "whishi": quantiles["95"] / 1e6,
            "fliers": [quantiles["0"] / 1e6, quantiles["100"] / 1e6],
        })
        p95.append(row["p95"] / 1e6)
        means.append(row["mean"] / 1e6)
    boxes = ax.bxp(
        stats,
        positions=np.arange(len(order)),
        widths=.52,
        patch_artist=True,
        showfliers=True,
        boxprops=dict(linewidth=.8),
        whiskerprops=dict(linewidth=.8),
        capprops=dict(linewidth=.8),
        medianprops=dict(linewidth=1.2),
        flierprops=dict(
            marker="o", markersize=2.6, markerfacecolor="#333333",
            markeredgecolor="#333333", alpha=.65),
    )
    for patch, color in zip(boxes["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_edgecolor("#333333")
        patch.set_alpha(.72)
    ax.scatter(
        np.arange(len(order)), means, marker="D", s=22, color="#111111",
        label=label("Mean", "均值"), zorder=4)
    ax.scatter(
        np.arange(len(order)), p95, marker="^", s=28, color="#FFFFFF",
        edgecolor="#111111", linewidth=.7,
        label=label("p95", "p95"), zorder=5)
    ax.set_xticks(np.arange(len(order)), display)
    ax.set_ylabel(label(
        "DWT cycles per inference (millions)",
        "单次推理 DWT 周期（百万）"))
    ax.set_ylim(.7, 3.35)
    ax.grid(axis="y", alpha=.22, linewidth=.6)
    ax.legend(
        loc="upper left", ncol=2, fontsize=6.2, handletextpad=.5,
        borderaxespad=.2,
    )
    ax.text(
        4.48, 3.28,
        label(
            "P vs B2 mean: +0.98%\nP vs Full mean: -51.60%",
            "P 相对 B2 均值：+0.98%\nP 相对完整均值：-51.60%"),
        ha="right",
        va="top",
        fontsize=6.1,
        color="#333333",
    )
    fig.tight_layout(pad=.3)
    save_figure(fig, "fig4_mcu_cycles")
    plt.close(fig)


def main():
    build_figure_1()
    build_figure_2()
    build_figure_3()
    build_figure_4()
    print(json.dumps({
        "status": "PASS_MANUSCRIPT_FIGURES",
        "output": str(OUT),
        "figures": 4,
    }, indent=2))


if __name__ == "__main__":
    main()
