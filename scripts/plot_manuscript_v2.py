"""Render the manuscript's Nature-style figure suite from verified project data.

Backend: Python/matplotlib only.
No experimental values are recomputed or selected using test outcomes.
The three schematics describe the frozen implementation; quantitative panels
read archived CSV/JSON artifacts and preserve seed-level observations.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from matplotlib.transforms import ScaledTranslation

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
plt.rcParams["svg.fonttype"] = "none"

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "manuscript_v2"
REPORT = ROOT / "reports" / "manuscript_v2"
QA_SCRIPTS = Path(os.environ.get("FERC_FIGURE_QA_DIR", ROOT / "tools" / "figure-qa"))
sys.path.insert(0, str(QA_SCRIPTS))

from audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402


COLORS = {
    "ink": "#1F2933",
    "muted": "#667085",
    "line": "#CBD5DF",
    "blue": "#315578",
    "blue_mid": "#6F8FA8",
    "blue_pale": "#DCEAF5",
    "teal_dark": "#176C68",
    "teal": "#58A8A4",
    "teal_pale": "#DDF2EF",
    "green": "#7DAE87",
    "green_pale": "#E3F0E3",
    "violet": "#746A9D",
    "violet_pale": "#E7E1F2",
    "rose": "#B65C68",
    "rose_pale": "#F5DFE3",
    "amber": "#B67A3E",
    "amber_pale": "#F5E7D7",
    "neutral_pale": "#EEF1F3",
    "white": "#FFFFFF",
}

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
METHOD_COLORS = {
    "B0": "#AAB4BE",
    "B1": "#818D9A",
    "B2": "#315578",
    "P-old": "#B67A3E",
    "Full": "#C8CED4",
    "P15-Control": "#8F86B0",
    "P15-A": "#6C9CA8",
    "P15-B": "#9D7AA8",
    "P15-C": "#79749D",
    "P15-Final": "#176C68",
}
METHOD_MARKERS = {
    "B0": "o",
    "B1": "s",
    "B2": "D",
    "P-old": "^",
    "Full": "v",
    "P15-Control": "P",
    "P15-A": "X",
    "P15-B": "<",
    "P15-C": ">",
    "P15-Final": "*",
}


def apply_style():
    mpl.rcParams.update(
        {
            "font.size": 7,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 6.2,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.8,
            "ytick.major.size": 2.8,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def panel_label(ax, label, x=-0.09, y=1.04):
    offset = ScaledTranslation(-1.5 / 72, 1.5 / 72, ax.figure.dpi_scale_trans)
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes + offset,
        fontsize=8,
        fontweight="bold",
        ha="left",
        va="bottom",
        color=COLORS["ink"],
    )


def clean_axes(ax, grid_axis="y"):
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.spines["left"].set_linewidth(0.7)
    ax.spines["bottom"].set_linewidth(0.7)
    if grid_axis:
        ax.grid(axis=grid_axis, color="#E7EAEE", linewidth=0.45, zorder=-10)
    else:
        ax.grid(False)


def box(
    ax,
    xy,
    width,
    height,
    title,
    body="",
    face=COLORS["neutral_pale"],
    edge=COLORS["line"],
    title_size=7.2,
    body_size=5.8,
    radius=0.8,
    linewidth=0.7,
    text_color=None,
):
    x, y = xy
    title_size = max(title_size, 5.8)
    body_size = max(body_size, 5.4)
    p = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle=f"round,pad=0.15,rounding_size={radius}",
        facecolor=face,
        edgecolor=edge,
        linewidth=linewidth,
    )
    ax.add_patch(p)
    text_color = text_color or COLORS["ink"]
    ax.text(
        x + width / 2,
        y + height * (0.62 if body else 0.5),
        title,
        ha="center",
        va="center",
        fontsize=title_size,
        color=text_color,
        fontweight="bold",
        linespacing=1.05,
    )
    if body:
        ax.text(
            x + width / 2,
            y + height * 0.28,
            body,
            ha="center",
            va="center",
            fontsize=body_size,
            color=text_color,
            linespacing=1.30,
        )
    return p


def arrow(ax, start, end, style="-|>", color=None, lw=0.9, ls="-", rad=0.0):
    arrow_patch = FancyArrowPatch(
        start,
        end,
        arrowstyle=style,
        mutation_scale=7,
        linewidth=lw,
        linestyle=ls,
        color=color or COLORS["blue"],
        connectionstyle=f"arc3,rad={rad}",
        shrinkA=2,
        shrinkB=2,
    )
    ax.add_patch(arrow_patch)


def save_figure(fig, stem, *, multi_panel=False, axes=None, panel_ids=None,
                row_groups=None, column_groups=None, require_labels=False,
                exemptions=None):
    OUT.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    if multi_panel:
        exemptions = [] if exemptions is None else exemptions
        if axes is not None and isinstance(axes, np.ndarray):
            axes = list(axes.ravel())
        require_matplotlib_panel_alignment(
            fig,
            axes=axes,
            panel_ids=panel_ids,
            row_groups=row_groups,
            column_groups=column_groups,
            exemptions=exemptions,
            require_panel_labels=require_labels,
            strict=True,
            json_out=str(REPORT / f"{stem}.alignment-layout.json"),
            overlay_svg=str(REPORT / f"{stem}.alignment-overlay.svg"),
        )
    fig.savefig(OUT / f"{stem}.svg", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{stem}.tiff", dpi=600, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{stem}.png", dpi=600, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def stage_panel(ax, xywh, number, title, face, accent):
    x, y, width, height = xywh
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0.12,rounding_size=0.55",
            facecolor=face,
            edgecolor=accent,
            linewidth=0.65,
        )
    )
    header_h = 3.1
    ax.add_patch(
        Polygon(
            [
                (x + 0.4, y + height - header_h),
                (x + width - 3.0, y + height - header_h),
                (x + width - 0.6, y + height - header_h / 2),
                (x + width - 3.0, y + height),
                (x + 0.4, y + height),
            ],
            closed=True,
            facecolor=accent,
            edgecolor=accent,
            linewidth=0.45,
        )
    )
    ax.text(
        x + 1.6,
        y + height - header_h / 2,
        f"{number}  {title}",
        ha="left",
        va="center",
        fontsize=6.3,
        fontweight="bold",
        color=COLORS["white"],
    )


def fig1_framework():
    fig, ax = plt.subplots(figsize=(7.2, 4.65))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 68)
    ax.axis("off")

    stage_panel(ax, (1.5, 35.5, 47.0, 30.5), "1", "Data protocol and frozen roles", "#F7FAFD", "#507A9B")
    stage_panel(ax, (51.5, 35.5, 47.0, 30.5), "2", "Shared INT8 multi-exit network", "#F7FCFB", "#398D88")
    stage_panel(ax, (1.5, 1.5, 47.0, 31.0), "3", "Causal routing and terminal gate", "#FCF9F7", "#9A7248")
    stage_panel(ax, (51.5, 1.5, 47.0, 31.0), "4", "Q15 export and MCU evidence", "#F8F9FA", "#687684")

    roles = [
        ("Train", "9 subj\n7,835"),
        ("Router", "2 subj\n1,885"),
        ("Pilot", "2 subj\n1,710"),
        ("Select", "2 subj\n1,758"),
        ("CP cal", "2 subj\n2,004"),
        ("CIC cal", "2 subj\n1,649"),
        ("Test", "5 subj\n4,698"),
    ]
    xs = [3.2, 9.8, 16.4, 23.0, 29.6, 36.2, 42.8]
    for i, ((head, body), x) in enumerate(zip(roles, xs)):
        face = COLORS["teal_pale"] if i == 6 else COLORS["white"]
        edge = COLORS["teal_dark"] if i == 6 else COLORS["line"]
        box(ax, (x, 46.0), 5.6, 10.7, head, body, face=face, edge=edge, title_size=5.5, body_size=4.9, radius=0.35)
        if i < len(roles) - 1:
            arrow(ax, (x + 5.7, 51.3), (xs[i + 1] - 0.08, 51.3), color=COLORS["blue_mid"], lw=0.55)
    ax.text(3.2, 40.9, "Subject-disjoint roles; historical test exposure retained", fontsize=5.7, color=COLORS["muted"])

    box(ax, (54.0, 47.2), 11.4, 8.5, "IMU window", "9 × 128\n50 Hz", face=COLORS["blue_pale"], edge=COLORS["blue_mid"], title_size=5.9, body_size=5.0, radius=0.35)
    box(ax, (67.5, 47.2), 13.2, 8.5, "Shared trunk", "8 / 16 / 24\n3,274 params", face=COLORS["blue_pale"], edge=COLORS["blue_mid"], title_size=5.9, body_size=5.0, radius=0.35)
    arrow(ax, (65.6, 51.45), (67.3, 51.45), color=COLORS["blue_mid"])
    for i, (lab, body) in enumerate([("Exit 1", "8×64"), ("Exit 2", "16×32"), ("Exit 3", "24×16")]):
        x = 83.0 + i * 5.1
        box(ax, (x, 47.2), 4.3, 8.5, lab, f"{body}\nevidence", face=COLORS["green_pale"], edge=COLORS["green"], title_size=5.3, body_size=4.7, radius=0.30)
        if i == 0:
            arrow(ax, (81.0, 51.45), (82.8, 51.45), color=COLORS["blue_mid"], lw=0.55)
        else:
            arrow(ax, (x - 0.45, 51.45), (x - 0.05, 51.45), color=COLORS["blue_mid"], lw=0.55)
    ax.text(54.0, 40.9, "Dirichlet evidence at all exits", fontsize=5.7, color=COLORS["muted"])

    box(ax, (3.1, 17.1), 13.1, 8.5, "Causal features", "evidence · entropy\nset · history · cost", face=COLORS["blue_pale"], edge=COLORS["blue_mid"], title_size=5.7, body_size=4.8, radius=0.35)
    box(ax, (18.5, 17.1), 13.7, 8.5, "Route value", "V = g − λc\nutility target", face=COLORS["violet_pale"], edge=COLORS["violet"], title_size=5.7, body_size=4.8, radius=0.35)
    box(ax, (34.5, 17.1), 11.3, 8.5, "B2-bound rule", "Final ≤ B2\nbudget check", face=COLORS["teal_pale"], edge=COLORS["teal"], title_size=5.7, body_size=4.8, radius=0.35)
    arrow(ax, (16.5, 21.35), (18.2, 21.35))
    arrow(ax, (32.5, 21.35), (34.2, 21.35))
    box(ax, (20.0, 5.2), 14.0, 7.7, "Terminal risk", "13-parameter score", face=COLORS["rose_pale"], edge=COLORS["rose"], title_size=5.7, body_size=4.8, radius=0.35)
    box(ax, (36.3, 5.2), 8.8, 7.7, "CIC gate", "accepted\nor NULL", face=COLORS["rose_pale"], edge=COLORS["rose"], title_size=5.7, body_size=4.8, radius=0.35)
    arrow(ax, (39.4, 16.8), (35.0, 12.9), ls="--", color=COLORS["teal_dark"], lw=0.75)
    arrow(ax, (34.3, 9.05), (36.0, 9.05))

    box(ax, (53.2, 20.0), 10.0, 8.1, "Q15 export", "int32 coefficients", face=COLORS["neutral_pale"], title_size=5.7, body_size=4.7, radius=0.35)
    box(ax, (65.0, 20.0), 12.1, 8.1, "Host = device", "46,980 calls\nzero mismatch", face=COLORS["teal_pale"], edge=COLORS["teal"], title_size=5.7, body_size=4.8, radius=0.35)
    box(ax, (78.9, 20.0), 17.0, 8.1, "STM32F103C8T6", "72 MHz · 64 KiB Flash\n20 KiB SRAM", face=COLORS["neutral_pale"], title_size=5.7, body_size=4.8, radius=0.35)
    arrow(ax, (63.6, 24.05), (64.8, 24.05))
    arrow(ax, (77.4, 24.05), (78.7, 24.05))
    box(
        ax,
        (53.2, 6.0),
        42.7,
        8.0,
        "Evidence boundary",
        "cycles measured · energy NOT_ESTABLISHED\nshared image: 10,914 B Flash / 15,320 B SRAM / 404 B stack",
        face=COLORS["amber_pale"],
        edge=COLORS["amber"],
        title_size=5.8,
        body_size=5.2,
        radius=0.35,
    )
    arrow(ax, (74.4, 19.7), (74.4, 14.3), color=COLORS["muted"], lw=0.75)

    fig.subplots_adjust(left=0.015, right=0.985, top=0.985, bottom=0.015)
    save_figure(fig, "Fig1_Framework")


def fig2_protocol():
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 54)
    ax.axis("off")
    ax.text(1, 51.0, "Subject-disjoint data roles and freeze sequence", fontsize=8.3, fontweight="bold", color=COLORS["blue"])
    roles = [
        ("Train", "2/3/5/9\n12/14/15\n22/23", COLORS["blue_pale"], COLORS["blue_mid"]),
        ("Router fit", "8/18", COLORS["violet_pale"], COLORS["violet"]),
        ("Pilot", "7/24", COLORS["green_pale"], COLORS["green"]),
        ("Model select", "4/11", COLORS["green_pale"], COLORS["green"]),
        ("CP cal", "1/21", COLORS["amber_pale"], COLORS["amber"]),
        ("CIC cal", "6/13", COLORS["rose_pale"], COLORS["rose"]),
        ("Test", "10/16/17\n19/20", COLORS["teal_pale"], COLORS["teal_dark"]),
    ]
    xs = np.linspace(3.0, 76.0, len(roles))
    for i, ((title, subjects, face, edge), x) in enumerate(zip(roles, xs)):
        box(ax, (x, 29.5), 10.0, 13.2, title, subjects, face=face, edge=edge, title_size=6.0, body_size=4.9, radius=0.35)
        if i < len(roles) - 1:
            arrow(ax, (x + 10.2, 36.1), (xs[i + 1] - 0.2, 36.1), lw=0.6, color=COLORS["blue_mid"])
    box(ax, (87.0, 29.5), 10.0, 13.2, "Sealed", "hash +\nmanifest", face=COLORS["neutral_pale"], title_size=6.0, body_size=4.9, radius=0.35)
    arrow(ax, (86.2, 36.1), (86.8, 36.1), lw=0.6, color=COLORS["blue_mid"])

    ax.text(3.0, 26.2, "Role transition", fontsize=5.8, color=COLORS["muted"])
    box(ax, (6.0, 12.8), 26.5, 9.0, "Development-only fitting", "router target · pilot grid\nfinite candidate selection", face=COLORS["violet_pale"], edge=COLORS["violet"], title_size=6.1, body_size=4.9, radius=0.35)
    box(ax, (37.0, 12.8), 24.5, 9.0, "Freeze complete policy", "route + terminal scorer\nbefore calibration", face=COLORS["rose_pale"], edge=COLORS["rose"], title_size=6.1, body_size=4.9, radius=0.35)
    box(ax, (66.0, 12.8), 27.0, 9.0, "One frozen evaluation", "test does not alter\nselection or threshold", face=COLORS["teal_pale"], edge=COLORS["teal_dark"], title_size=6.1, body_size=4.9, radius=0.35)
    arrow(ax, (32.8, 17.3), (36.7, 17.3))
    arrow(ax, (61.8, 17.3), (65.7, 17.3))
    arrow(ax, (50, 29.2), (50, 22.1), ls="--", color=COLORS["violet"], lw=0.8)

    ax.add_patch(Rectangle((2, 2), 96, 5.1, facecolor="#FFF8EE", edgecolor="#E8C9A5", linewidth=0.5))
    ax.text(50, 4.55, "Historical test subjects are exposed · HAR windows remain dependent · CIC values are empirical diagnostics",
            ha="center", va="center", fontsize=5.4, color=COLORS["ink"])
    fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.02)
    save_figure(fig, "Fig2_Protocol")


def fig3_routing():
    fig, ax = plt.subplots(figsize=(7.2, 4.85))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 66)
    ax.axis("off")
    ax.text(1, 63.0, "Causal routing objective and complete-policy acceptance", fontsize=8.8, fontweight="bold", color=COLORS["blue"])

    # Offline supervision lane.
    ax.add_patch(Rectangle((1.5, 47.0), 96.5, 13.4, facecolor="#FAFBFD", edgecolor=COLORS["line"], linewidth=0.6))
    ax.text(3.2, 58.2, "Offline supervision", fontsize=6.1, fontweight="bold", color=COLORS["muted"])
    box(ax, (4.0, 48.5), 24.0, 7.7, "Labels + forced B2 destination", "used only to construct targets", face=COLORS["green_pale"], edge=COLORS["green"], title_size=6.3, body_size=5.0)
    box(ax, (34.8, 48.5), 21.0, 7.7, "Utility target", "correct +1/9\nwrong −1", face=COLORS["green_pale"], edge=COLORS["green"], title_size=6.5, body_size=5.1)
    box(ax, (62.5, 48.5), 22.0, 7.7, "Ridge routing head", "two linear exits\n20 parameters", face=COLORS["violet_pale"], edge=COLORS["violet"], title_size=6.5, body_size=5.1)
    arrow(ax, (28.2, 52.35), (34.6, 52.35), color=COLORS["blue_mid"], lw=0.7)
    arrow(ax, (55.9, 52.35), (62.3, 52.35), color=COLORS["blue_mid"], lw=0.7)
    ax.text(90.0, 52.35, "fit and\nfreeze", ha="center", va="center", fontsize=5.6, color=COLORS["violet"])

    # Online routing lane.
    ax.text(1.5, 43.0, "Online routing", fontsize=6.1, fontweight="bold", color=COLORS["muted"])
    box(ax, (3.0, 28.0), 18.0, 11.5, "Current evidence", "probabilities · entropy\nset statistics", face=COLORS["blue_pale"], edge=COLORS["blue_mid"], title_size=6.6, body_size=5.1)
    box(ax, (24.5, 28.0), 18.0, 11.5, "Causal features", "current + visited history\nfrozen cost constants", face=COLORS["blue_pale"], edge=COLORS["blue_mid"], title_size=6.6, body_size=5.1)
    box(ax, (46.0, 28.0), 19.0, 11.5, "Net route value", "V = g − λc\ng: learned benefit", face=COLORS["violet_pale"], edge=COLORS["violet"], title_size=6.6, body_size=5.1)
    box(ax, (68.5, 28.0), 13.2, 11.5, "Budget", "MAC cap\nand depth", face=COLORS["amber_pale"], edge=COLORS["amber"], title_size=6.5, body_size=5.1)
    box(ax, (85.0, 28.0), 11.5, 11.5, "Stop /\ncontinue", "conservative\nB2 bound", face=COLORS["teal_pale"], edge=COLORS["teal"], title_size=6.4, body_size=5.0)
    arrow(ax, (21.2, 33.75), (24.3, 33.75))
    arrow(ax, (42.7, 33.75), (45.8, 33.75))
    arrow(ax, (65.2, 33.75), (68.3, 33.75))
    arrow(ax, (81.9, 33.75), (84.8, 33.75))
    arrow(ax, (73.8, 48.3), (55.2, 39.8), ls="--", color=COLORS["violet"], lw=0.85)

    # Terminal acceptance lane.
    ax.text(1.5, 24.2, "Terminal acceptance", fontsize=6.1, fontweight="bold", color=COLORS["muted"])
    box(ax, (15.0, 10.0), 22.0, 10.5, "Terminal risk", "13 frozen parameters\nranking score", face=COLORS["rose_pale"], edge=COLORS["rose"], title_size=6.6, body_size=5.1)
    box(ax, (42.0, 10.0), 21.0, 10.5, "CIC fixed sequence", "epsilon = .10\ndelta = .05", face=COLORS["rose_pale"], edge=COLORS["rose"], title_size=6.6, body_size=5.1)
    box(ax, (68.0, 10.0), 19.0, 10.5, "Accept / NULL", "one terminal label\nor no output", face=COLORS["teal_pale"], edge=COLORS["teal"], title_size=6.6, body_size=5.1)
    arrow(ax, (37.2, 15.25), (41.8, 15.25))
    arrow(ax, (63.2, 15.25), (67.8, 15.25))
    arrow(ax, (90.7, 27.8), (28.0, 20.8), ls="--", color=COLORS["teal_dark"], lw=0.85)

    ax.add_patch(Rectangle((1.5, 1.0), 96.8, 6.8, facecolor="#F3F6F8", edgecolor=COLORS["line"], linewidth=0.6))
    ax.text(4, 4.5, "Contract", fontsize=6.0, fontweight="bold", color=COLORS["ink"], va="center")
    ax.text(
        13,
        4.5,
        "Online: current and visited exits only.   Offline: labels and one-step destination.   No accepted sample → NULL denominator.",
        fontsize=5.4,
        color=COLORS["ink"],
        va="center",
    )
    fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.02)
    save_figure(fig, "Fig3_Routing")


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


def fig4_main():
    d, g = aggregate_software()
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.2), gridspec_kw={"width_ratios": [1.35, 1, 1]})
    ax = axes[0]
    clean_axes(ax, "both")
    for method in METHOD_ORDER:
        q = d[d.method == method]
        ax.scatter(
            q.acceptance * 100,
            q.risk * 100,
            s=13,
            marker=METHOD_MARKERS[method],
            color=METHOD_COLORS[method],
            alpha=0.38,
            linewidths=0,
        )
        row = g[g.method == method].iloc[0]
        ax.scatter(
            row.acceptance * 100,
            row.risk * 100,
            s=34 if method != "P15-Final" else 52,
            marker=METHOD_MARKERS[method],
            color=METHOD_COLORS[method],
            edgecolors="black" if method == "P15-Final" else COLORS["white"],
            linewidths=0.45,
            zorder=4,
        )
    mean_rows = g.set_index("method")
    ax.axhline(10, color=COLORS["muted"], ls="--", lw=0.6)
    ax.set_xlim(78.5, 87)
    ax.set_ylim(5.5, 10.7)
    ax.set_xlabel("Acceptance (%)")
    ax.set_ylabel("Selective risk (%)")
    panel_label(ax, "a", x=-0.13, y=1.03)

    ax = axes[1]
    clean_axes(ax, "both")
    b2 = d[d.method == "B2"].set_index("seed")
    fin = d[d.method == "P15-Final"].set_index("seed")
    delta_risk = (fin.risk - b2.risk) * 100
    delta_ca = (fin.correct_acceptance - b2.correct_acceptance) * 100
    for seed in sorted(d.seed.unique()):
        ax.scatter(delta_risk.loc[seed], delta_ca.loc[seed], s=30, color=COLORS["teal_dark"], zorder=3)
    ax.axhline(0, color=COLORS["muted"], lw=0.65)
    ax.axvline(0, color=COLORS["muted"], lw=0.65)
    ax.set_xlabel("Δ selective risk (pp)")
    ax.set_ylabel("Δ correct acceptance (pp)")
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-0.65, 1.25)
    panel_label(ax, "b", x=-0.23, y=1.03)

    ax = axes[2]
    clean_axes(ax, "x")
    bars = []
    for i, method in enumerate(METHOD_ORDER):
        row = g[g.method == method].iloc[0]
        value = 100 if math.isnan(row.mean_cycles) else row.mean_cycles / g[g.method == "B2"].mean_cycles.iloc[0] * 100
        if math.isnan(value):
            value = np.nan
        if np.isfinite(value):
            bars.append((method, value))
    y = np.arange(len(bars))[::-1]
    for yi, (method, value) in zip(y, bars):
        ax.plot([100, value], [yi, yi], color=METHOD_COLORS[method], lw=1.6, solid_capstyle="round")
        ax.scatter(value, yi, s=35, marker=METHOD_MARKERS[method], color=METHOD_COLORS[method], edgecolors="white", linewidths=0.4, zorder=3)
    ax.axvline(100, color=COLORS["blue"], ls="--", lw=0.65)
    ax.set_yticks(y, [m for m, _ in bars])
    ax.set_xlim(85, 190)
    ax.set_xlabel("Estimated mean cycles\n(B2 = 100)")
    panel_label(ax, "c", x=-0.15, y=1.03)

    legend_handles = [
        plt.Line2D(
            [0],
            [0],
            marker=METHOD_MARKERS[method],
            linestyle="",
            markerfacecolor=METHOD_COLORS[method],
            markeredgecolor="white",
            markersize=5,
            label=method,
        )
        for method in METHOD_ORDER
    ]
    fig.legend(
        handles=legend_handles,
        labels=METHOD_ORDER,
        loc="lower center",
        ncol=5,
        frameon=False,
        fontsize=5.8,
        columnspacing=1.0,
        handletextpad=0.3,
        bbox_to_anchor=(0.5, 0.005),
    )
    fig.subplots_adjust(left=0.075, right=0.985, top=0.91, bottom=0.30, wspace=0.62)
    save_figure(
        fig,
        "Fig4_Main_Results",
        multi_panel=True,
        axes=axes,
        panel_ids=["a", "b", "c"],
        row_groups=[["a", "b", "c"]],
        require_labels=True,
        exemptions=[
            {
                "panels": ["a"],
                "checks": ["panel-width"],
                "reason": "The operating-point panel is the hero evidence and intentionally wider than the two support panels.",
            }
        ],
    )


def fig5_ablation():
    d, g = aggregate_software()
    families = ["P15-Control", "P15-A", "P15-B", "P15-C", "P15-Final"]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.15))
    ax_a, ax_b, ax_c, ax_d = axes.ravel()
    for label, ax in zip(["a", "b", "c", "d"], axes.ravel()):
        panel_label(ax, label, x=-0.18, y=1.03)

    for ax, metric, ylabel in [
        (ax_a, "risk", "Selective risk (%)"),
        (ax_b, "correct_acceptance", "Correct acceptance (%)"),
    ]:
        values = [g[g.method == m][metric].iloc[0] * 100 for m in families]
        ax.bar(np.arange(len(families)), values, color=[METHOD_COLORS[m] for m in families], edgecolor="white", linewidth=0.6)
        for i, m in enumerate(families):
            seeds = d[d.method == m][metric].to_numpy() * 100
            ax.scatter(np.full(len(seeds), i), seeds, s=12, color=COLORS["ink"], alpha=0.55, linewidths=0, zorder=4)
            ax.errorbar(i, values[i], yerr=seeds.std(ddof=1), fmt="none", ecolor=COLORS["ink"], elinewidth=0.55, capsize=1.4, zorder=3)
        ax.set_xticks(np.arange(len(families)), ["Ctrl", "A", "B", "C", "Final"])
        ax.set_ylabel(ylabel)
        clean_axes(ax, "y")

    b2_cycle_reference = float(g[g.method == "B2"].mean_cycles.iloc[0])
    for i, m in enumerate(families):
        q = d[d.method == m]
        ratio = q.mean_cycles_estimated / b2_cycle_reference * 100
        ax_c.scatter(np.full(len(q), i), ratio, s=18, color=METHOD_COLORS[m], alpha=0.62, linewidths=0)
        ax_c.scatter(i, ratio.mean(), s=58, marker=METHOD_MARKERS[m], color=METHOD_COLORS[m], edgecolors="white", linewidths=0.5, zorder=4)
        ax_c.errorbar(i, ratio.mean(), yerr=ratio.std(ddof=1), fmt="none", ecolor=METHOD_COLORS[m], elinewidth=0.6, capsize=1.5)
    ax_c.axhline(100, color=COLORS["blue"], ls="--", lw=0.65)
    ax_c.set_xticks(np.arange(len(families)), ["Ctrl", "A", "B", "C", "F"])
    ax_c.set_xlim(-0.8, 4.8)
    ax_c.tick_params(axis="x", pad=10)
    ax_c.set_xlabel("P15 policy family")
    ax_c.set_ylabel("Estimated mean cycles\n(B2 = 100)")
    ax_c.set_ylim(88, 202)
    ax_c.patch.set_alpha(0)
    clean_axes(ax_c, "both")

    diag_paths = sorted((ROOT / "results" / "p9-eefp-diagnosis").glob("motionsense-s*/diagnosis.json"))
    all_diag = [json.loads(path.read_text(encoding="utf-8")) for path in diag_paths]
    transitions = []
    routes = []
    for diag in all_diag:
        for tr in diag["exit_diagnostics"]["transitions"]:
            transitions.append(
                {
                    "seed": diag["seed"],
                    "pair": f"{tr['from_exit']}→{tr['to_exit']}",
                    **{k: tr["fractions"][k] * 100 for k in ["CC", "WC", "WW", "CW"]},
                }
            )
        for route in diag["routes"]:
            routes.append({
                "seed": diag["seed"],
                "variant": route["variant"],
                "unnecessary": route["exit1_unnecessary_fraction_of_continued"] * 100,
                "repair_recall": route["exit1_repairable_recall"] * 100,
            })
    tr_df = pd.DataFrame(transitions)
    route_df = pd.DataFrame(routes)
    pair_order = ["1→2", "2→3"]
    groups = []
    for pair in pair_order:
        q = tr_df[tr_df.pair == pair]
        groups.append([q.CC.mean(), q.WC.mean(), q.WW.mean(), q.CW.mean()])
    matrix = np.array(groups)
    im = ax_d.imshow(matrix, cmap="YlGnBu", vmin=0, vmax=90, aspect="auto")
    ax_d.set_yticks(range(2), pair_order)
    ax_d.set_xticks(range(4), ["CC", "WC", "WW", "CW"])
    ax_d.set_xlabel("Correctness transition: first letter = source exit, second = destination")
    for (i, j), value in np.ndenumerate(matrix):
        ax_d.text(j, i, f"{value:.1f}%", ha="center", va="center", fontsize=8.0, color="white" if value > 58 else COLORS["ink"])
    ax_d.set_title("Mean correctness transition, fixed Motionsense seeds", fontsize=7.2, pad=5)
    ax_d.tick_params(length=0)
    for spine in ax_d.spines.values():
        spine.set_visible(False)

    fig.subplots_adjust(left=0.08, right=0.98, top=0.94, bottom=0.10, wspace=0.50, hspace=0.62)
    save_figure(
        fig,
        "Fig5_Ablation_Transitions",
        multi_panel=True,
        axes=axes,
        panel_ids=["a", "b", "c", "d"],
        row_groups=[["a", "b"], ["c", "d"]],
        column_groups=[["a", "c"], ["b", "d"]],
        require_labels=True,
    )


def fig6_hardware():
    d = pd.read_csv(ROOT / "reports" / "p15" / "device_metrics.csv").set_index("method")
    methods = METHOD_ORDER
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.15))
    ax_a, ax_b, ax_c, ax_d = axes.ravel()
    for label, ax in zip(["a", "b", "c", "d"], axes.ravel()):
        panel_label(ax, label, x=-0.22, y=1.03)

    ax_a.scatter(d.loc[methods, "acceptance"] * 100, d.loc[methods, "risk"] * 100, s=34, c=[METHOD_COLORS[m] for m in methods], edgecolors="white", linewidths=0.5)
    ax_a.axhline(10, color=COLORS["muted"], ls="--", lw=0.65)
    ax_a.set_xlabel("Acceptance (%)")
    ax_a.set_ylabel("Selective risk (%)")
    ax_a.set_xlim(82.0, 101.0)
    ax_a.set_ylim(5.8, 16)
    clean_axes(ax_a, "both")

    y = np.arange(len(methods))[::-1]
    for yi, m in zip(y, methods):
        mean = d.loc[m, "mean_cycles"] / 1e6
        p95 = d.loc[m, "p95_cycles"] / 1e6
        ax_b.plot([mean, p95], [yi, yi], color=METHOD_COLORS[m], lw=1.2, alpha=0.7)
        ax_b.scatter(mean, yi, s=25, color=METHOD_COLORS[m], marker="o", edgecolors="white", linewidths=0.4, zorder=3)
        ax_b.scatter(p95, yi, s=25, color=METHOD_COLORS[m], marker="D", alpha=0.65, edgecolors="white", linewidths=0.4, zorder=3)
    ax_b.set_yticks(y, methods)
    ax_b.set_xlabel("Measured DWT cycles (million)")
    ax_b.set_xlim(1.2, 3.5)
    clean_axes(ax_b, "x")

    exits = np.asarray(
        [
            json.loads(d.loc[m, "exit_counts"])
            if isinstance(d.loc[m, "exit_counts"], str)
            else d.loc[m, "exit_counts"]
            for m in methods
        ],
        dtype=float,
    )
    exit_pct = exits / exits.sum(axis=1, keepdims=True) * 100
    left = np.zeros(len(methods))
    exit_colors = ["#C9DAEA", "#8FB0C7", "#315578"]
    for k, label in enumerate(["Exit 1", "Exit 2", "Exit 3"]):
        ax_c.barh(np.arange(len(methods))[::-1], exit_pct[:, k], left=left, color=exit_colors[k], edgecolor="white", linewidth=0.45, label=label)
        left += exit_pct[:, k]
    ax_c.set_yticks(np.arange(len(methods))[::-1], methods)
    ax_c.set_xlim(0, 100)
    ax_c.set_xlabel("Exit usage (%)")
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3)
    clean_axes(ax_c, None)

    footprint = pd.DataFrame(
        {
            "Component": ["Flash", "Static SRAM", "Observed stack", "Reserve"],
            "Bytes": [10914, 15320, 404, 2048],
            "Color": [COLORS["blue"], COLORS["teal"], COLORS["amber"], COLORS["neutral_pale"]],
        }
    )
    x = np.arange(len(footprint))
    ax_d.bar(x, footprint.Bytes / 1024, color=footprint.Color, edgecolor=COLORS["ink"], linewidth=0.5)
    for xi, value in zip(x, footprint.Bytes):
        ax_d.text(xi, value / 1024 + 0.6, f"{value:,} B", ha="center", va="bottom", fontsize=5.8)
    ax_d.axhline(20, color=COLORS["rose"], ls="--", lw=0.8)
    ax_d.text(2.9, 20.4, "SRAM limit 20 KiB", ha="right", va="bottom", fontsize=5.8, color=COLORS["rose"])
    ax_d.set_xticks(x, ["Flash", "SRAM", "Stack", "Reserve"])
    ax_d.set_ylabel("Memory (KiB)")
    ax_d.set_ylim(0, 22)
    clean_axes(ax_d, "y")

    legend_handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            markerfacecolor=METHOD_COLORS[method],
            markeredgecolor="white",
            markersize=4.5,
            label=method,
        )
        for method in methods
    ]
    fig.legend(
        handles=legend_handles,
        labels=methods,
        loc="lower center",
        ncol=5,
        frameon=False,
        fontsize=5.6,
        columnspacing=0.9,
        handletextpad=0.3,
        bbox_to_anchor=(0.5, 0.004),
    )
    fig.subplots_adjust(left=0.07, right=0.98, top=0.94, bottom=0.20, wspace=0.54, hspace=0.58)
    save_figure(
        fig,
        "Fig6_Hardware",
        multi_panel=True,
        axes=[ax_a, ax_b, ax_c, ax_d],
        panel_ids=["a", "b", "c", "d"],
        row_groups=[["a", "b"], ["c", "d"]],
        column_groups=[["a", "c"], ["b", "d"]],
        require_labels=True,
    )


def fig7_components():
    p = json.loads((ROOT / "results" / "p15" / "component_profile.json").read_text(encoding="utf-8"))
    means = np.asarray(p["mean_by_exit"])
    mins = np.asarray(p["min_by_exit"])
    maxs = np.asarray(p["max_by_exit"])
    assert np.all(means[means > 0] > 0)
    assert np.all(mins[mins > 0] > 0)
    assert np.all(maxs[maxs > 0] > 0)
    labels = ["Conv", "Pool", "Evidence\nhead", "Base\ndecision", "Feature\nconstruction", "Old\ncorrection", "New\nlinear", "Terminal\nrisk", "Accept\ngate"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.1), gridspec_kw={"width_ratios": [1.75, 1]})
    ax_a, ax_b = axes
    panel_label(ax_a, "a", x=-0.24, y=1.02)
    panel_label(ax_b, "b", x=-0.18, y=1.02)
    y = np.arange(len(labels))
    colors = ["#315578", "#6F8FA8", "#9AB3C4"]
    markers = ["o", "s", "^"]
    for k in range(3):
        vals = means[k]
        pos = vals > 0
        yy = y[pos] + (k - 1) * 0.18
        ax_a.hlines(yy, mins[k, pos], maxs[k, pos], color=colors[k], lw=0.9, alpha=0.38)
        ax_a.scatter(vals[pos], yy, s=22, marker=markers[k], color=colors[k], label=f"Exit {k + 1}", zorder=3)
    ax_a.set_xscale("log")
    ax_a.set_xlim(15, 3.2e6)
    ax_a.set_xticks([1e2, 1e3, 1e4, 1e5, 1e6], ["100", "1k", "10k", "100k", "1M"])
    ax_a.set_yticks(y, labels)
    ax_a.invert_yaxis()
    ax_a.set_xlabel("Measured inclusive DWT cycles (log scale)")
    ax_a.tick_params(axis="y", labelsize=7.4)
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=3, fontsize=7.0)
    clean_axes(ax_a, "x")

    bars = [
        ("Exit 1 feature / new head", means[0, 4] / means[0, 6]),
        ("Exit 2 feature / new head", means[1, 4] / means[1, 6]),
        ("Base decision / new head", means[0, 3] / means[0, 6]),
    ]
    yy = np.arange(len(bars))[::-1]
    for yi, (name, value) in zip(yy, bars):
        ax_b.hlines(yi, 0, value, color=COLORS["teal"], lw=2.0)
        ax_b.scatter(value, yi, s=45, color=COLORS["teal_dark"], edgecolors="white", linewidths=0.5, zorder=3)
    ax_b.set_yticks(yy, [name for name, _ in bars])
    ax_b.tick_params(axis="y", labelsize=7.4)
    ax_b.set_xlim(0, 36)
    ax_b.set_xlabel("Cost relative to new linear head")
    clean_axes(ax_b, None)
    fig.subplots_adjust(left=0.16, right=0.98, top=0.92, bottom=0.17, wspace=0.7)
    save_figure(
        fig,
        "Fig7_Component_Cost",
        multi_panel=True,
        axes=[ax_a, ax_b],
        panel_ids=["a", "b"],
        row_groups=[["a", "b"]],
        require_labels=True,
    )


def fig8_boundaries():
    dataset_paths = {
        "KU-HAR": ROOT / "results" / "expansion-kuhar-five-seed-clean" / "summary.json",
        "WISDM-2019": ROOT / "results" / "expansion-wisdm2019-five-seed-clean" / "summary.json",
        "HARTH": ROOT / "results" / "expansion-harth-five-seed-clean" / "summary.json",
        "HAR70+": ROOT / "results" / "expansion-har70plus-five-seed-clean" / "summary.json",
        "HHAR-F0": ROOT / "results" / "expansion-hhar-f0-five-seed-clean" / "summary.json",
        "HHAR-F1": ROOT / "results" / "expansion-hhar-f1-five-seed-clean" / "summary.json",
        "HHAR-F2": ROOT / "results" / "expansion-hhar-f2-five-seed-clean" / "summary.json",
    }
    rows = []
    for name, path in dataset_paths.items():
        data = json.loads(path.read_text(encoding="utf-8"))
        criteria = data["success_protocol"]["criteria"]
        rows.append(
            {
                "dataset": name,
                "acceptance": criteria["P-B2 acceptance > 0"],
                "risk": criteria["P-B2 selective risk < 0"],
                "macs": criteria["P-B2 mean MACs < 0"],
                "accuracy": criteria["P-B2 accuracy >= -0.01"],
                "joint_nonnull": criteria["B2 and P CIC non-NULL"],
            }
        )
    gate = pd.DataFrame(rows).set_index("dataset")
    matrix = gate.to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw={"width_ratios": [1.55, 1]})
    ax_a, ax_b = axes
    panel_label(ax_a, "a", x=-0.27, y=1.02)
    panel_label(ax_b, "b", x=-0.24, y=1.02)
    im = ax_a.imshow(matrix, cmap="YlGnBu", vmin=0, vmax=5, aspect="auto")
    ax_a.set_xticks(range(matrix.shape[1]), ["Acceptance", "Risk", "MACs", "Accuracy", "Joint\nnon-NULL"])
    ax_a.set_yticks(range(matrix.shape[0]), gate.index)
    for (i, j), value in np.ndenumerate(matrix):
        ax_a.text(j, i, f"{value}/5", ha="center", va="center", fontsize=7, color="white" if value >= 4 else COLORS["ink"])
    ax_a.set_title("Predefined positive-seed support", fontsize=7.2, pad=4)
    ax_a.tick_params(length=0)
    for spine in ax_a.spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(im, ax=ax_a, fraction=0.024, pad=0.02)
    cbar.set_label("Positive seeds")
    cbar.ax.tick_params(labelsize=6)

    p14 = json.loads((ROOT / "results" / "p14" / "full-study-20261118" / "analysis.json").read_text(encoding="utf-8"))
    values = np.asarray(p14["P_B2_percent_by_block"])
    ax_b.scatter(np.arange(1, 6), values, s=38, color=COLORS["amber"], edgecolors="white", linewidths=0.5)
    ax_b.plot(np.arange(1, 6), values, color=COLORS["amber"], lw=0.8, alpha=0.65)
    ax_b.axhline(0, color=COLORS["muted"], lw=0.65)
    ax_b.set_xticks(np.arange(1, 6))
    ax_b.set_xlim(0.6, 5.4)
    ax_b.set_ylim(-0.5, 7)
    ax_b.set_xlabel("Temporal block (one board)")
    ax_b.set_ylabel("P-old / B2 proxy difference (%)")
    ax_b.text(0.04, 0.94, "instrument-relative\nNOT joules", transform=ax_b.transAxes, ha="left", va="top", fontsize=5.8, color=COLORS["muted"])
    clean_axes(ax_b, "y")

    fig.subplots_adjust(left=0.15, right=0.98, top=0.90, bottom=0.20, wspace=0.58)
    save_figure(
        fig,
        "Fig8_Evidence_Boundary",
        multi_panel=True,
        axes=[ax_a, ax_b],
        panel_ids=["a", "b"],
        row_groups=[["a", "b"]],
        require_labels=True,
    )


def write_manifest():
    outputs = sorted(OUT.glob("*"))
    payload = {
        "backend": "python/matplotlib",
        "style_reference": "two CCF-A papers supplied by the user; style only, no content or artwork copied",
        "figure_contracts": {
            "Fig1_Framework": "Complete auditable system; schematic-led composite.",
            "Fig2_Protocol": "Subject-disjoint roles and frozen sequence; process schematic.",
            "Fig3_Routing": "Separate route benefit from terminal acceptance; mechanism schematic.",
            "Fig4_Main_Results": "Mixed software operating-point trade-off.",
            "Fig5_Ablation_Transitions": "Component-cost/utility ablations and correctness transitions.",
            "Fig6_Hardware": "Q15 device operating point, cycles, exit use and memory.",
            "Fig7_Component_Cost": "Measured MCU component decomposition.",
            "Fig8_Evidence_Boundary": "Cross-dataset gate and non-Joule proxy boundary.",
        },
        "files": {p.name: p.stat().st_size for p in outputs},
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / "figure_manifest.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main():
    apply_style()
    fig1_framework()
    fig2_protocol()
    fig3_routing()
    fig4_main()
    fig5_ablation()
    fig6_hardware()
    fig7_components()
    fig8_boundaries()
    write_manifest()
    print(f"Rendered 8 figures to {OUT}")


if __name__ == "__main__":
    main()
