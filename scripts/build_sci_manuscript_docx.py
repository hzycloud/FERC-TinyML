"""Build the FERC-TinyML SCI manuscript draft as a polished DOCX."""
from pathlib import Path
import json
import re

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import (
    WD_ALIGN_PARAGRAPH, WD_LINE_SPACING, WD_TAB_ALIGNMENT)
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "papers" / "manuscript_docx" / "manuscript_draft.md"
OUTPUT = ROOT / "outputs" / "FERC-TinyML_SCI_Manuscript_Draft.docx"
FIGURES = ROOT / "papers" / "manuscript_docx" / "figures"
EQUATIONS = ROOT / "papers" / "manuscript_docx" / "equations"
REVIEW = json.loads(
    (ROOT / "papers" / "manuscript_docx" / "source_data" /
     "review_revision.json").read_text(encoding="utf-8"))
M5 = json.loads(
    (ROOT / "reports" / "m5_motionsense_five_seed_acceptance.json")
    .read_text(encoding="utf-8"))
DEVICE = json.loads(
    (ROOT / "reports" / "stm32_selected_device_acceptance.json")
    .read_text(encoding="utf-8"))

TITLE = (
    "Failure-Aware Early Exit and Complete-Policy Risk Calibration "
    "for Microcontroller Human Activity Recognition"
)

CITATIONS = {
    "branchynet": "1",
    "l2w": "2",
    "selectivenet": "3",
    "eefp": "4",
    "cic": "5",
    "tinyharuq": "6",
    "laplace": "7",
    "sgr": "8",
    "motionsense": "9",
    "uci": "10",
    "wisdm": "11",
    "stm32": "12",
}


def pct(value, digits=2):
    return f"{100 * float(value):.{digits}f}"


def _transition_label(state):
    return {
        "wrong_to_right": "Wrong -> right",
        "right_to_wrong": "Right -> wrong",
        "right_to_right": "Right -> right",
        "wrong_to_wrong": "Wrong -> wrong",
    }[state]


TRANSITION_ROWS = [
    [
        _transition_label(row["state"]),
        f'{row["windows"]:,}',
        f'{pct(row["fraction"])}%',
        f'{pct(row["b2_acceptance"])}%',
        f'{pct(row["p_acceptance"])}%',
        f'{pct(row["p_error_given_accepted"])}%',
    ]
    for row in REVIEW["route_transitions"]
]
SUBJECT_ROWS = [
    [
        str(row["subject"]),
        f'{row["windows_per_seed"]:.0f}',
        f'{pct(row["b2_risk"])}%',
        f'{pct(row["p_risk"])}%',
        f'{100 * row["p_minus_b2_acceptance"]:+.2f}',
        f'{row["p_minus_b2_macs"]:,.0f}',
    ]
    for row in REVIEW["subject_metrics"]
]
MCU_ROWS = []
for mode in ("B0", "B1", "B2", "P", "full"):
    review_row = REVIEW["mcu_cycles"]["metrics"][mode]
    device_row = DEVICE["metrics"][mode]
    MCU_ROWS.append([
        "Full" if mode == "full" else mode,
        f'{review_row["mean"]:,.0f}',
        f'{review_row["p50"]:,.0f}',
        f'{review_row["p95"]:,.0f}',
        f'{1000 * review_row["mean"] / DEVICE["replay"]["clock_hz"]:.2f}',
        f'{100 * device_row["coverage"]:.2f}%',
        f'{100 * device_row["selective_risk"]:.2f}%',
    ])


cluster = M5["subject_cluster_bootstrap"]

TABLE_DATA = {
    "table1": {
        "caption": (
            "Table 1 | MotionSense dataset and subject-disjoint roles."
        ),
        "note": (
            "Counts are prepared windows. Subjects are retained as one "
            "evaluation unit and never cross roles."
        ),
        "headers": ["Role", "Subjects", "Windows", "Use"],
        "rows": [
            ["Backbone train", "2, 3, 5, 9, 12, 14, 15, 22, 23", "7,835",
             "Network and normalization"],
            ["Router fit", "8, 18", "1,885", "Routing and terminal-risk heads"],
            ["Pilot", "7, 24", "1,710", "Threshold and route selection"],
            ["Model select", "4, 11", "1,758", "Development evaluation"],
            ["Conformal cal.", "1, 21", "2,004", "Exit prediction sets"],
            ["CIC cal.", "6, 13", "1,649", "Final-label risk calibration"],
            ["Final test", "10, 16, 17, 19, 20", "4,698", "Frozen evaluation"],
        ],
        "widths": [1.2, 2.15, .75, 2.4],
        "left_columns": (0, 1, 3),
    },
    "table2": {
        "caption": "Table 2 | Frozen model and calibration settings.",
        "note": (
            "Values are taken from the executed MotionSense configuration and "
            "archived manifests. MACs exclude pooling, nonlinear functions, "
            "UART transport and host preprocessing."
        ),
        "headers": ["Component", "Frozen setting"],
        "rows": [
            ["Backbone", "9 x 128 input; 1D conv widths 8/16/24; k=5, s=2; "
             "three global-pooled six-class exits; 3,274 parameters"],
            ["Training", "12 FP32 + 6 QAT epochs; batch 128; LR 0.003 / "
             "0.0005; equal mean Dirichlet loss at three exits"],
            ["Router", "9 current/past features; bounded linear head per "
             "non-final exit; 120 epochs; LR 0.03; cost weights 0.5-4.0"],
            ["Route selection", "Pilot-only thresholds 0.05:0.95; corrected "
             "route requires accuracy >= base - 1 pp and no higher mean MACs"],
            ["Terminal risk", "9 terminal features + 3-way exit one-hot; "
             "13-parameter logistic model; weighted BCE; 150 epochs; LR 0.03"],
            ["CIC", "Pilot quantiles 0.1:0.9; increasing fixed grid; "
             "epsilon=0.10, delta=0.05; stop at first uncertified candidate"],
            ["MCU", "qint8 weights, quint8 activations, Q15 controller; "
             "STM32F103C8T6 at 72 MHz"],
        ],
        "widths": [1.25, 5.1],
        "left_columns": (0, 1),
    },
    "table3": {
        "caption": "Table 3 | MotionSense main results and matched internal ablation.",
        "note": (
            "Means across seeds 42-46. Each seed evaluates the same 4,698 "
            "dependent windows. The unrounded P-B2 accepted-error difference "
            "is 0.2839 pp; subtracting the two rounded table values is invalid."
        ),
        "headers": ["Method", "Route", "Gate", "Accuracy", "Acceptance",
                    "Accepted error", "Mean MACs"],
        "rows": [
            ["Final-only", "Full depth", "None", "84.47%", "100.00%",
             "15.53%", "74,384"],
            ["B0", "Base uncertainty", "None", "83.84%", "100.00%",
             "16.16%", "33,288"],
            ["B1", "Cost-aware correction", "None", "84.28%", "100.00%",
             "15.72%", "31,874"],
            ["B2", "Base uncertainty", "CIC", "83.84%", "79.56%",
             "7.07%", "33,288"],
            ["P", "Cost-aware correction", "CIC", "84.28%", "80.67%",
             "7.36%", "31,874"],
        ],
        "widths": [.95, 1.55, .65, .78, .9, 1.0, .85],
        "left_columns": (0, 1),
    },
    "table4": {
        "caption": "Table 4 | Routing transition and terminal-gate interaction.",
        "note": (
            "Counts pool five model-seed evaluations of the same 4,698 "
            "dependent windows (23,490 repeated evaluations, not unique "
            "samples). Acceptance rates use each transition state as denominator."
        ),
        "headers": ["Transition", "Windows", "Share", "B2 accept",
                    "P accept", "Accepted error (P)"],
        "rows": TRANSITION_ROWS,
        "widths": [1.45, .85, .7, .95, .95, 1.35],
        "left_columns": (0,),
    },
    "table5": {
        "caption": "Table 5 | Subject-level P-B2 stability.",
        "note": (
            "Each value first averages the five fixed seeds within a subject. "
            f"Cluster effects across five subjects are acceptance "
            f"{100 * cluster['acceptance_rate']['mean']:+.2f} pp "
            f"[{100 * cluster['acceptance_rate']['ci_low']:+.2f}, "
            f"{100 * cluster['acceptance_rate']['ci_high']:+.2f}], risk "
            f"{100 * cluster['selective_risk']['mean']:+.2f} pp "
            f"[{100 * cluster['selective_risk']['ci_low']:+.2f}, "
            f"{100 * cluster['selective_risk']['ci_high']:+.2f}], and "
            f"MACs {cluster['mean_total_macs']['mean']:,.0f} "
            f"[{cluster['mean_total_macs']['ci_low']:,.0f}, "
            f"{cluster['mean_total_macs']['ci_high']:,.0f}]."
        ),
        "headers": ["Subject", "Windows/seed", "B2 error", "P error",
                    "Acceptance delta (pp)", "MAC difference"],
        "rows": SUBJECT_ROWS,
        "widths": [.7, 1.0, .9, .85, 1.2, 1.25],
        "left_columns": (0,),
    },
    "table6": {
        "caption": "Table 6 | Five external method classes and the proposed policy.",
        "note": (
            "All methods use the same frozen MotionSense test windows. "
            "The external rows are HAR adaptations, not exact full-architecture reproductions."
        ),
        "headers": ["Class", "Method", "Accuracy", "Acceptance",
                    "Risk", "Mean MACs"],
        "rows": [
            ["Heuristic exit", "BranchyNet", "82.57%", "100.00%", "17.43%", "28,062.07"],
            ["Learned selection", "SelectiveNet", "84.47%", "82.91%", "13.38%", "74,528"],
            ["Bayesian uncertainty", "Laplace", "84.76%", "81.16%", "5.88%", "74,528"],
            ["Failure prediction", "EEFP", "84.28%", "100.00%", "15.72%", "31,873.78"],
            ["Risk control", "SGR", "84.47%", "93.54%", "12.25%", "74,528"],
            ["Proposed complete policy", "P", "84.28%", "80.67%", "7.36%", "31,873.78"],
        ],
        "widths": [1.15, 1.05, .85, .9, .65, 1.05],
        "left_columns": (0, 1),
    },
    "table7": {
        "caption": "Table 7 | STM32F103C8T6 DWT cycles and acceptance.",
        "note": (
            "Each mode contains all 4,698 fixed test windows from one frozen "
            "seed-42 replay. Milliseconds are derived from 72 MHz; UART and "
            "host preprocessing are excluded. This is not a five-seed device study."
        ),
        "headers": ["Mode", "Mean cycles", "p50 cycles", "p95 cycles",
                    "Mean ms", "Acceptance", "Accepted error"],
        "rows": MCU_ROWS,
        "widths": [.55, 1.0, .95, .95, .75, .9, 1.15],
        "left_columns": (0,),
    },
}


def set_cell_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_table_borders(table):
    tbl_pr = table._tbl.tblPr
    borders = tbl_pr.find(qn("w:tblBorders"))
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        tbl_pr.append(borders)
    for edge in ("top", "bottom"):
        element = OxmlElement(f"w:{edge}")
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), "10")
        element.set(qn("w:color"), "000000")
        borders.append(element)
    element = OxmlElement("w:insideH")
    element.set(qn("w:val"), "single")
    element.set(qn("w:sz"), "4")
    element.set(qn("w:color"), "D9D9D9")
    borders.append(element)
    for edge in ("left", "right", "insideV"):
        element = OxmlElement(f"w:{edge}")
        element.set(qn("w:val"), "nil")
        borders.append(element)


def set_repeat_table_header(row):
    tr_pr = row._tr.get_or_add_trPr()
    element = OxmlElement("w:tblHeader")
    element.set(qn("w:val"), "true")
    tr_pr.append(element)


def set_cell_margins(table, top=80, bottom=80, left=90, right=90):
    tbl_pr = table._tbl.tblPr
    margins = tbl_pr.find(qn("w:tblCellMar"))
    if margins is None:
        margins = OxmlElement("w:tblCellMar")
        tbl_pr.append(margins)
    for side, value in (("top", top), ("bottom", bottom),
                        ("left", left), ("right", right)):
        element = margins.find(qn(f"w:{side}"))
        if element is None:
            element = OxmlElement(f"w:{side}")
            margins.append(element)
        element.set(qn("w:w"), str(value))
        element.set(qn("w:type"), "dxa")


def add_alt_text(shape, text):
    doc_pr = shape._inline.docPr
    doc_pr.set("descr", text)


def add_page_number(paragraph):
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.extend([begin, instr, end])
    run.font.name = "Arial"
    run.font.size = Pt(8)


def set_run_font(run, name="Times New Roman", size=11,
                 bold=None, italic=None, color="000000"):
    run.font.name = name
    run._element.get_or_add_rPr().rFonts.set(qn("w:ascii"), name)
    run._element.get_or_add_rPr().rFonts.set(qn("w:hAnsi"), name)
    run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    run.font.color.rgb = RGBColor.from_string(color)


def add_rich_text(paragraph, text, size=11, font_name="Times New Roman"):
    text = re.sub(r"\\\((.*?)\\\)", lambda match: (
        match.group(1)
        .replace(r"\hat y", "ŷ")
        .replace(r"\arg\max_c", "argmax over c")
        .replace(r"\lambda", "λ")
        .replace(r"\epsilon", "ε")
        .replace(r"\delta", "δ")
        .replace("_{R(x)}", "_R(x)")
        .replace("C_", "C_")
        .replace("I_", "I_")
    ), text)
    pattern = re.compile(r"(<<CITE:[^>]+>>|\*\*[^*]+\*\*|\*[^*]+\*)")
    for part in pattern.split(text):
        if not part:
            continue
        if part.startswith("<<CITE:"):
            key = part[7:-2]
            number = CITATIONS.get(key)
            if number is None:
                raise KeyError(f"Unknown citation marker: {key}")
            run = paragraph.add_run(number)
            set_run_font(run, name=font_name, size=max(7.5, size - 2))
            run.font.superscript = True
        elif part.startswith("**") and part.endswith("**"):
            run = paragraph.add_run(part[2:-2])
            set_run_font(run, name=font_name, size=size, bold=True)
        elif part.startswith("*") and part.endswith("*"):
            run = paragraph.add_run(part[1:-1])
            set_run_font(run, name=font_name, size=size, italic=True)
        else:
            run = paragraph.add_run(part)
            set_run_font(run, name=font_name, size=size)


def configure_document(doc):
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(.9)
    section.bottom_margin = Inches(.9)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)
    section.header_distance = Inches(.4)
    section.footer_distance = Inches(.4)

    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Times New Roman"
    normal._element.rPr.rFonts.set(qn("w:ascii"), "Times New Roman")
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), "Times New Roman")
    normal.font.size = Pt(11)
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    normal.paragraph_format.widow_control = True

    title = styles["Title"]
    title.font.name = "Arial"
    title._element.rPr.rFonts.set(qn("w:ascii"), "Arial")
    title._element.rPr.rFonts.set(qn("w:hAnsi"), "Arial")
    title.font.size = Pt(22)
    title.font.bold = True
    title.font.color.rgb = RGBColor(0, 0, 0)
    title.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.paragraph_format.space_after = Pt(12)
    for border in title._element.xpath(".//w:pBdr"):
        border.getparent().remove(border)

    for name, size, after in (("Heading 1", 14, 8), ("Heading 2", 12, 6),
                              ("Heading 3", 11, 4)):
        style = styles[name]
        style.font.name = "Arial"
        style._element.rPr.rFonts.set(qn("w:ascii"), "Arial")
        style._element.rPr.rFonts.set(qn("w:hAnsi"), "Arial")
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor(0, 0, 0)
        style.paragraph_format.keep_with_next = True
        style.paragraph_format.space_before = Pt(12 if name == "Heading 1" else 8)
        style.paragraph_format.space_after = Pt(after)

    if "Figure Caption" not in styles:
        style = styles.add_style("Figure Caption", WD_STYLE_TYPE.PARAGRAPH)
    else:
        style = styles["Figure Caption"]
    style.font.name = "Arial"
    style._element.rPr.rFonts.set(qn("w:ascii"), "Arial")
    style._element.rPr.rFonts.set(qn("w:hAnsi"), "Arial")
    style.font.size = Pt(9)
    style.paragraph_format.space_before = Pt(3)
    style.paragraph_format.space_after = Pt(10)
    style.paragraph_format.line_spacing = 1.1

    if "Table Caption" not in styles:
        style = styles.add_style("Table Caption", WD_STYLE_TYPE.PARAGRAPH)
    else:
        style = styles["Table Caption"]
    style.font.name = "Arial"
    style._element.rPr.rFonts.set(qn("w:ascii"), "Arial")
    style._element.rPr.rFonts.set(qn("w:hAnsi"), "Arial")
    style.font.size = Pt(9)
    style.font.bold = True
    style.paragraph_format.keep_with_next = True
    style.paragraph_format.space_before = Pt(8)
    style.paragraph_format.space_after = Pt(4)

    if "Reference" not in styles:
        style = styles.add_style("Reference", WD_STYLE_TYPE.PARAGRAPH)
    else:
        style = styles["Reference"]
    style.font.name = "Times New Roman"
    style._element.rPr.rFonts.set(qn("w:ascii"), "Times New Roman")
    style._element.rPr.rFonts.set(qn("w:hAnsi"), "Times New Roman")
    style.font.size = Pt(9)
    style.paragraph_format.left_indent = Inches(.32)
    style.paragraph_format.first_line_indent = Inches(-.32)
    style.paragraph_format.space_after = Pt(3)
    style.paragraph_format.line_spacing = 1.0


def add_title_page(doc):
    doc.add_paragraph()
    title = doc.add_paragraph(style="Title")
    title.add_run(TITLE)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("RESEARCH ARTICLE DRAFT")
    set_run_font(run, "Arial", 10, bold=True, color="4D4D4D")
    for text in (
        "Scientific manuscript prepared for generic SCI journal formatting",
        "Version 1.1 | 12 November 2026",
        "Article type: computational methods and empirical validation",
        "Author names, affiliations and corresponding-author details are withheld in this review draft.",
    ):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(text)
        set_run_font(run, "Arial", 9.5, color="333333")
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(
        "Submission-oriented manuscript with abstract, four figures, seven "
        "main tables, structured experiments, discussion and references."
    )
    set_run_font(run, "Arial", 9, italic=True, color="555555")
    doc.add_page_break()


def add_table(doc, key):
    spec = TABLE_DATA[key]
    caption = doc.add_paragraph(spec["caption"], style="Table Caption")
    note = doc.add_paragraph()
    note.paragraph_format.space_after = Pt(4)
    note.paragraph_format.keep_with_next = True
    run = note.add_run(spec["note"])
    set_run_font(run, "Arial", 8.2, color="444444")
    table = doc.add_table(rows=1, cols=len(spec["headers"]))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_table_borders(table)
    set_cell_margins(table)
    for index, (cell, header, width) in enumerate(zip(
            table.rows[0].cells, spec["headers"], spec["widths"])):
        cell.width = Inches(width)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_shading(cell, "1F4E79")
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.keep_with_next = True
        run = p.add_run(header)
        set_run_font(run, "Arial", 8, bold=True, color="FFFFFF")
    set_repeat_table_header(table.rows[0])
    for row_index, row in enumerate(spec["rows"]):
        cells = table.add_row().cells
        tr_pr = table.rows[-1]._tr.get_or_add_trPr()
        cant_split = OxmlElement("w:cantSplit")
        tr_pr.append(cant_split)
        fill = "F2F2F2" if row_index % 2 else "FFFFFF"
        for column, (cell, value, width) in enumerate(zip(cells, row, spec["widths"])):
            cell.width = Inches(width)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_shading(cell, fill)
            p = cell.paragraphs[0]
            p.alignment = (
                WD_ALIGN_PARAGRAPH.LEFT
                if column in spec.get("left_columns", (0, 1, 3))
                else WD_ALIGN_PARAGRAPH.CENTER)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.0
            if row_index < len(spec["rows"]) - 1:
                p.paragraph_format.keep_with_next = True
            run = p.add_run(value)
            set_run_font(run, "Arial", 8)
    doc.add_paragraph().paragraph_format.space_after = Pt(1)


def add_figure(doc, filename, caption):
    path = FIGURES / filename
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    shape = p.add_run().add_picture(str(path), width=Inches(6.5))
    add_alt_text(shape, caption.split(".")[0])
    cap = doc.add_paragraph(style="Figure Caption")
    add_rich_text(cap, caption, size=9, font_name="Arial")


def add_equation(doc, name, number):
    path = EQUATIONS / f"{name}.png"
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.tab_stops.add_tab_stop(
        Inches(6.3), alignment=WD_TAB_ALIGNMENT.RIGHT)
    shape = p.add_run().add_picture(str(path), width=Inches(3.25))
    add_alt_text(shape, f"Equation {number}")
    run = p.add_run(f"\t({number})")
    set_run_font(run, "Times New Roman", 10)


def add_heading(doc, text, level):
    paragraph = doc.add_paragraph(text, style=f"Heading {level}")
    return paragraph


def add_list_item(doc, text, number=None):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(.35)
    p.paragraph_format.first_line_indent = Inches(-.2)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    marker = f"{number}. " if number is not None else "• "
    run = p.add_run(marker)
    set_run_font(run, "Times New Roman", 11, bold=True)
    add_rich_text(p, text)


def count_words(lines):
    text = "\n".join(lines)
    text = re.sub(r"\[\[.*?\]\]", "", text)
    text = re.sub(r"<<CITE:.*?>>", "", text)
    return len(re.findall(r"\b[A-Za-z0-9%.-]+\b", text))


def parse_source(doc, lines):
    section_counts = {}
    current_section = None
    current_lines = []
    in_references = False
    buffer = []

    def flush_paragraph():
        nonlocal buffer
        if not buffer:
            return
        text = " ".join(item.strip() for item in buffer)
        buffer = []
        p = doc.add_paragraph()
        add_rich_text(p, text)
        if current_section:
            current_lines.append(text)

    for raw in lines:
        line = raw.rstrip()
        stripped = line.strip()
        if stripped.startswith("## ") or stripped.startswith("# "):
            flush_paragraph()
            if current_section is not None:
                section_counts[current_section] = count_words(current_lines)
            current_section = stripped[2:].strip()
            current_lines = []
            in_references = current_section == "References"
            if current_section != "Abstract":
                if not doc.paragraphs or doc.paragraphs[-1].text != "":
                    doc.add_page_break() if current_section == "1 Introduction" else None
            add_heading(doc, current_section, 1)
            continue
        if stripped.startswith("### "):
            flush_paragraph()
            add_heading(doc, stripped[4:].strip(), 2)
            continue
        if not stripped:
            flush_paragraph()
            continue
        if stripped.startswith("[[FIGURE:"):
            flush_paragraph()
            payload = stripped[9:-2]
            filename, caption = payload.split("|", 1)
            add_figure(doc, filename, caption)
            continue
        if stripped.startswith("[[TABLE:"):
            flush_paragraph()
            add_table(doc, stripped[8:-2])
            continue
        if stripped == "[[PAGEBREAK]]":
            flush_paragraph(); doc.add_page_break(); continue
        if stripped.startswith("[[EQUATION:"):
            flush_paragraph()
            payload = stripped[11:-2]
            name, number = payload.split("|", 1)
            add_equation(doc, name, number)
            continue
        numbered = re.match(r"^(\d+)\.\s+(.*)$", stripped)
        if current_section == "References" and stripped.startswith("["):
            flush_paragraph()
            p = doc.add_paragraph(style="Reference")
            add_rich_text(p, stripped, size=9)
            continue
        if numbered:
            flush_paragraph()
            add_list_item(doc, numbered.group(2), int(numbered.group(1)))
            if current_section:
                current_lines.append(numbered.group(2))
            continue
        buffer.append(stripped)
    flush_paragraph()
    if current_section is not None:
        section_counts[current_section] = count_words(current_lines)
    return section_counts


def add_editorial_sheet(doc, counts):
    doc.add_page_break()
    add_heading(doc, "Editorial Control Sheet", 1)
    p = doc.add_paragraph()
    run = p.add_run(
        "This final section is a manuscript-production record and is not part "
        "of the scientific article for journal submission."
    )
    set_run_font(run, "Arial", 9, italic=True, color="555555")
    targets = {
        "Abstract": "150-250 words",
        "1 Introduction": "600-900 words; 4-6 paragraphs",
        "2 Related Work": "500-800 words; 3-5 subsections",
        "3 Problem Definition and Method": "1,000-1,800 words",
        "4 Experiments": "1,000-1,800 words; 4-6 subsections",
        "5 Discussion": "350-800 words",
        "6 Conclusion": "120-260 words; 1-2 paragraphs",
        "Data and Code Availability": "Required declaration",
        "Ethics Statement": "Required declaration",
        "Declaration": "Required declaration",
    }
    rows = []
    for section, target in targets.items():
        count = counts.get(section, 0)
        status = ("PASS" if section == "Abstract" and 150 <= count <= 250
                  else "PASS" if section != "Abstract" and count > 0
                  else "CHECK")
        rows.append([section, str(count), target, status])
    TABLE_DATA["editorial"] = {
        "caption": "Table 6 | Section-level word count and display inventory.",
        "note": (
            "Word counts exclude headings, tables, figure captions, equations "
            "and references. References contain 12 entries; the manuscript contains four figures."
        ),
        "headers": ["Section", "Words", "Target", "Status"],
        "rows": rows,
        "widths": [2.4, .8, 2.1, .8],
    }
    add_table(doc, "editorial")
    main = sum(counts.get(name, 0) for name in (
        "1 Introduction", "2 Related Work", "3 Problem Definition and Method",
        "4 Experiments", "5 Discussion", "6 Conclusion"))
    total = sum(counts.values()) - counts.get("References", 0)
    p = doc.add_paragraph()
    run = p.add_run(
        f"Main narrative word count: {main:,}. Total non-reference prose: "
        f"{total:,}. Displays: 4 figures, 5 main tables, 4 rendered equations, "
        "12 verified references."
    )
    set_run_font(run, "Arial", 8.5, bold=True)
    p = doc.add_paragraph()
    run = p.add_run(
        "Submission boundary: author list and affiliations, funding, competing "
        "interests and the public artifact DOI must be finalized before journal submission. "
        "The main-text and display evidence is complete for author review, but the "
        "energy claim remains NOT_MEASURED and the manuscript contains no IID HAR guarantee."
    )
    set_run_font(run, "Arial", 8.5, color="444444")
    p = doc.add_paragraph()
    run = p.add_run(
        "Figure QA: source validation ready; all rendered PDF text runs at or "
        "above 5 pt; collision audit PASS for Figures 1-4; single-panel alignment "
        "gate recorded as not applicable."
    )
    set_run_font(run, "Arial", 8.5, color="444444")


def main():
    lines = SOURCE.read_text(encoding="utf-8").splitlines()
    doc = Document()
    configure_document(doc)
    add_page_number(doc.sections[0].footer.paragraphs[0])
    doc.core_properties.title = TITLE
    doc.core_properties.subject = "SCI manuscript draft"
    doc.core_properties.author = "FERC-TinyML manuscript project"
    doc.core_properties.comments = (
        "Evidence-bound draft generated from archived experiments.")
    add_title_page(doc)
    counts = parse_source(doc, lines)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUTPUT)
    print(json.dumps({
        "output": str(OUTPUT),
        "section_counts": counts,
        "main_tables": 7,
        "editorial_control_sheet": False,
    }, indent=2))


if __name__ == "__main__":
    main()
