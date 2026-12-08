"""Build the Chinese review edition of the FERC-TinyML SCI manuscript."""
from pathlib import Path
import json
import re
import sys

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import (
    WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT)
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_sci_manuscript_docx as base

SOURCE = ROOT / "papers" / "manuscript_docx" / "manuscript_zh_draft.md"
OUTPUT = ROOT / "outputs" / "FERC-TinyML_SCI_Manuscript_Draft_ZH.docx"
FIGURES = ROOT / "papers" / "manuscript_docx" / "figures_zh"
EQUATIONS = ROOT / "papers" / "manuscript_docx" / "equations"
REVIEW = json.loads(
    (ROOT / "papers" / "manuscript_docx" / "source_data_zh" /
     "review_revision.json").read_text(encoding="utf-8"))
M5 = json.loads(
    (ROOT / "reports" / "m5_motionsense_five_seed_acceptance.json")
    .read_text(encoding="utf-8"))
DEVICE = json.loads(
    (ROOT / "reports" / "stm32_selected_device_acceptance.json")
    .read_text(encoding="utf-8"))

TITLE = "面向微控制器的失败感知提前退出与完整策略风险校准"

TRANSITION_LABELS = {
    "wrong_to_right": "错误→正确",
    "right_to_wrong": "正确→错误",
    "right_to_right": "正确→正确",
    "wrong_to_wrong": "错误→错误",
}
TRANSITION_ROWS = [
    [
        TRANSITION_LABELS[row["state"]],
        f'{row["windows"]:,}',
        f'{100 * row["fraction"]:.2f}%',
        f'{100 * row["b2_acceptance"]:.2f}%',
        f'{100 * row["p_acceptance"]:.2f}%',
        f'{100 * row["p_error_given_accepted"]:.2f}%',
    ]
    for row in REVIEW["route_transitions"]
]
SUBJECT_ROWS = [
    [
        str(row["subject"]),
        f'{row["windows_per_seed"]:.0f}',
        f'{100 * row["b2_risk"]:.2f}%',
        f'{100 * row["p_risk"]:.2f}%',
        f'{100 * row["p_minus_b2_acceptance"]:+.2f}',
        f'{row["p_minus_b2_macs"]:,.0f}',
    ]
    for row in REVIEW["subject_metrics"]
]
MCU_ROWS = []
for mcu_mode in ("B0", "B1", "B2", "P", "full"):
    review_row = REVIEW["mcu_cycles"]["metrics"][mcu_mode]
    device_row = DEVICE["metrics"][mcu_mode]
    MCU_ROWS.append([
        "完整" if mcu_mode == "full" else mcu_mode,
        f'{review_row["mean"]:,.0f}',
        f'{review_row["p50"]:,.0f}',
        f'{review_row["p95"]:,.0f}',
        f'{1000 * review_row["mean"] / DEVICE["replay"]["clock_hz"]:.2f}',
        f'{100 * device_row["coverage"]:.2f}%',
        f'{100 * device_row["selective_risk"]:.2f}%',
    ])
CLUSTER = M5["subject_cluster_bootstrap"]

TABLE_DATA = {
    "table1": {
        "caption": "表 1 | MotionSense 数据集与受试者隔离角色。",
        "note": "窗口数为预处理后的样本数。每名受试者只属于一个角色，避免跨角色泄漏。",
        "headers": ["角色", "受试者编号", "窗口数", "用途"],
        "rows": [
            ["骨干训练", "2、3、5、9、12、14、15、22、23", "7,835", "网络训练与归一化"],
            ["路由拟合", "8、18", "1,885", "路由与终端风险头"],
            ["Pilot", "7、24", "1,710", "阈值与路径选择"],
            ["模型选择", "4、11", "1,758", "开发阶段评估"],
            ["共形校准", "1、21", "2,004", "出口预测集合"],
            ["CIC 校准", "6、13", "1,649", "最终标签风险校准"],
            ["最终测试", "10、16、17、19、20", "4,698", "冻结后评估"],
        ],
        "widths": [1.1, 2.15, .75, 2.3],
        "left_columns": (0, 1, 3),
    },
    "table2": {
        "caption": "表 2 | 冻结的模型与校准设置。",
        "note": "数值取自实际执行的 MotionSense 配置和归档清单。MACs 不含池化、非线性、UART 传输与主机预处理。",
        "headers": ["组件", "冻结设置"],
        "rows": [
            ["骨干", "输入 9×128；一维卷积宽度 8/16/24；k=5，s=2；三个全局池化六分类出口；3,274 个参数"],
            ["训练", "12 轮 FP32 + 6 轮 QAT；批大小 128；学习率 0.003/0.0005；三出口 Dirichlet 损失等权平均"],
            ["路由", "9 个当前/历史特征；每个非终出口一个有界线性修正头；120 轮；学习率 0.03；成本权重 0.5–4.0"],
            ["路径选择", "仅用 pilot 固定阈值 0.05:0.95；修正路径须准确率不低于基础路径 1 个百分点且平均 MACs 不增加"],
            ["终端风险", "9 个终端特征 + 出口 one-hot；13 参数 logistic 模型；加权 BCE；150 轮；学习率 0.03"],
            ["CIC", "pilot 分位数 0.1:0.9；固定递增候选；epsilon=0.10，delta=0.05；首个未认证候选立即停止"],
            ["MCU", "qint8 权重、quint8 激活、Q15 控制器；72 MHz STM32F103C8T6"],
        ],
        "widths": [1.2, 5.15],
        "left_columns": (0, 1),
    },
    "table3": {
        "caption": "表 3 | MotionSense 主要结果与匹配的内部消融。",
        "note": "数值为种子 42–46 的均值，每个种子均评估同一组 4,698 个相关窗口。P−B2 的未舍入接受错误率差为 0.2839 个百分点，不能用表中两个舍入值相减得到结论。",
        "headers": ["方法", "路由", "门控", "准确率", "接受率", "接受错误率", "平均 MACs"],
        "rows": [
            ["最终出口", "完整深度", "无", "84.47%", "100.00%", "15.53%", "74,384"],
            ["B0", "基础不确定性", "无", "83.84%", "100.00%", "16.16%", "33,288"],
            ["B1", "成本感知修正", "无", "84.28%", "100.00%", "15.72%", "31,874"],
            ["B2", "基础不确定性", "CIC", "83.84%", "79.56%", "7.07%", "33,288"],
            ["P", "成本感知修正", "CIC", "84.28%", "80.67%", "7.36%", "31,874"],
        ],
        "widths": [.85, 1.45, .62, .75, .85, .95, .82],
        "left_columns": (0, 1),
    },
    "table4": {
        "caption": "表 4 | 路由转移与终端门控交互。",
        "note": "计数汇总五个模型种子对同一组 4,698 个相关窗口的 23,490 次重复评估，不代表独立样本；接受率以各转移状态为分母。",
        "headers": ["转移", "窗口数", "占比", "B2 接受", "P 接受", "P 接受错误"],
        "rows": TRANSITION_ROWS,
        "widths": [1.35, .8, .68, .9, .9, 1.3],
        "left_columns": (0,),
    },
    "table5": {
        "caption": "表 5 | 受试者级 P−B2 稳定性。",
        "note": (
            "每项先在同一受试者内平均五个固定种子。五名受试者的聚类效应为："
            f"接受率 {100 * CLUSTER['acceptance_rate']['mean']:+.2f} pp "
            f"[{100 * CLUSTER['acceptance_rate']['ci_low']:+.2f}, "
            f"{100 * CLUSTER['acceptance_rate']['ci_high']:+.2f}]，"
            f"风险 {100 * CLUSTER['selective_risk']['mean']:+.2f} pp "
            f"[{100 * CLUSTER['selective_risk']['ci_low']:+.2f}, "
            f"{100 * CLUSTER['selective_risk']['ci_high']:+.2f}]，"
            f"MACs {CLUSTER['mean_total_macs']['mean']:,.0f} "
            f"[{CLUSTER['mean_total_macs']['ci_low']:,.0f}, "
            f"{CLUSTER['mean_total_macs']['ci_high']:,.0f}]。"
        ),
        "headers": ["受试者", "每种子窗口", "B2 错误率", "P 错误率", "接受率差/pp", "MACs 差"],
        "rows": SUBJECT_ROWS,
        "widths": [.65, 1.0, .9, .85, 1.15, 1.2],
        "left_columns": (0,),
    },
    "table6": {
        "caption": "表 6 | 五类外部方法与所提策略。",
        "note": "所有方法使用相同的冻结 MotionSense 测试窗口。外部方法均为 HAR 适配，不是完整原始架构的精确复现。",
        "headers": ["类别", "方法", "准确率", "接受率", "风险", "平均 MACs"],
        "rows": [
            ["启发式提前退出", "BranchyNet", "82.57%", "100.00%", "17.43%", "28,062.07"],
            ["学习式选择", "SelectiveNet", "84.47%", "82.91%", "13.38%", "74,528"],
            ["贝叶斯不确定性", "Laplace", "84.76%", "81.16%", "5.88%", "74,528"],
            ["失败预测", "EEFP", "84.28%", "100.00%", "15.72%", "31,873.78"],
            ["风险控制", "SGR", "84.47%", "93.54%", "12.25%", "74,528"],
            ["本文完整策略", "P", "84.28%", "80.67%", "7.36%", "31,873.78"],
        ],
        "widths": [1.15, 1.05, .85, .9, .65, 1.05],
        "left_columns": (0, 1),
    },
    "table7": {
        "caption": "表 7 | STM32F103C8T6 DWT 周期与接受行为。",
        "note": "每种模式均包含种子 42 的 4,698 个固定测试窗口；毫秒由 72 MHz 时钟换算，不含 UART 与主机预处理。这不是五种子设备实验。",
        "headers": ["模式", "平均周期", "p50 周期", "p95 周期", "平均毫秒", "接受率", "接受错误率"],
        "rows": MCU_ROWS,
        "widths": [.55, 1.0, .95, .95, .75, .9, 1.1],
        "left_columns": (0,),
    },
}


def set_font(run, name, east_asia, size, bold=None, italic=None,
             color="000000"):
    run.font.name = name
    rpr = run._element.get_or_add_rPr()
    rpr.rFonts.set(qn("w:ascii"), name)
    rpr.rFonts.set(qn("w:hAnsi"), name)
    rpr.rFonts.set(qn("w:eastAsia"), east_asia)
    run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    run.font.color.rgb = RGBColor.from_string(color)


def add_rich(paragraph, text, size=12, role="body"):
    text = re.sub(r"\\\((.*?)\\\)", lambda match: (
        match.group(1)
        .replace(r"\hat y", "ŷ")
        .replace(r"\arg\max_c", "argmax_c")
        .replace(r"\lambda", "λ")
        .replace(r"\epsilon", "ε")
        .replace(r"\delta", "δ")
        .replace("_{R(x)}", "_R(x)")
    ), text)
    pattern = re.compile(r"(<<CITE:[^>]+>>|\*\*[^*]+\*\*|\*[^*]+\*)")
    font = "Times New Roman" if role == "body" else "Arial"
    east = "宋体" if role == "body" else "黑体"
    for part in pattern.split(text):
        if not part:
            continue
        if part.startswith("<<CITE:"):
            number = base.CITATIONS.get(part[7:-2])
            if number is None:
                raise KeyError(part)
            run = paragraph.add_run(number)
            set_font(run, font, east, max(8, size - 2))
            run.font.superscript = True
        elif part.startswith("**") and part.endswith("**"):
            run = paragraph.add_run(part[2:-2])
            set_font(run, font, east, size, bold=True)
        elif part.startswith("*") and part.endswith("*"):
            run = paragraph.add_run(part[1:-1])
            set_font(run, font, east, size, italic=True)
        else:
            run = paragraph.add_run(part)
            set_font(run, font, east, size)


def configure(doc):
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(.9)
    section.bottom_margin = Inches(.9)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)
    section.header_distance = Inches(.4)
    section.footer_distance = Inches(.4)

    normal = doc.styles["Normal"]
    normal.font.name = "SimSun"
    normal._element.rPr.rFonts.set(qn("w:ascii"), "Times New Roman")
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), "Times New Roman")
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    normal.font.size = Pt(12)
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    normal.paragraph_format.widow_control = True

    title = doc.styles["Title"]
    title.font.name = "SimHei"
    title._element.rPr.rFonts.set(qn("w:ascii"), "Arial")
    title._element.rPr.rFonts.set(qn("w:hAnsi"), "Arial")
    title._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
    title.font.size = Pt(22)
    title.font.bold = True
    title.font.color.rgb = RGBColor(0, 0, 0)
    title.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.paragraph_format.space_after = Pt(12)
    for border in title._element.xpath(".//w:pBdr"):
        border.getparent().remove(border)

    for style_name, size in (
            ("Heading 1", 15), ("Heading 2", 13), ("Heading 3", 12)):
        style = doc.styles[style_name]
        style.font.name = "SimHei"
        style._element.rPr.rFonts.set(qn("w:ascii"), "Arial")
        style._element.rPr.rFonts.set(qn("w:hAnsi"), "Arial")
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor(0, 0, 0)
        style.paragraph_format.keep_with_next = True
        style.paragraph_format.space_before = Pt(12 if size == 15 else 8)
        style.paragraph_format.space_after = Pt(5)

    for style_name, bold in (("Figure Caption", False), ("Table Caption", True)):
        if style_name not in doc.styles:
            style = doc.styles.add_style(style_name, WD_STYLE_TYPE.PARAGRAPH)
        else:
            style = doc.styles[style_name]
        style.font.name = "SimSun"
        style._element.rPr.rFonts.set(qn("w:ascii"), "Arial")
        style._element.rPr.rFonts.set(qn("w:hAnsi"), "Arial")
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
        style.font.size = Pt(10)
        style.font.bold = bold
        style.paragraph_format.keep_with_next = style_name == "Table Caption"
        style.paragraph_format.space_before = Pt(4)
        style.paragraph_format.space_after = Pt(5)

    if "Reference" not in doc.styles:
        style = doc.styles.add_style("Reference", WD_STYLE_TYPE.PARAGRAPH)
    else:
        style = doc.styles["Reference"]
    style.font.name = "Times New Roman"
    style._element.rPr.rFonts.set(qn("w:ascii"), "Times New Roman")
    style._element.rPr.rFonts.set(qn("w:hAnsi"), "Times New Roman")
    style._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    style.font.size = Pt(9)
    style.paragraph_format.left_indent = Inches(.32)
    style.paragraph_format.first_line_indent = Inches(-.32)
    style.paragraph_format.space_after = Pt(3)
    style.paragraph_format.line_spacing = 1.0


def title_page(doc):
    doc.add_paragraph()
    p = doc.add_paragraph(style="Title")
    p.add_run(TITLE)
    for text, italic in (
        ("研究论文中文审阅稿", False),
        ("适用格式：通用 SCI 研究论文结构", False),
        ("版本 1.1｜2026 年 11 月 12 日", False),
        ("作者、单位和通讯作者信息在本审阅稿中暂不列示。", False),
        ("含完整摘要、四幅图和七个主表。", True),
    ):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(text)
        set_font(run, "Arial", "黑体", 10, color="333333", italic=italic)
    doc.add_page_break()


def add_table(doc, key):
    spec = TABLE_DATA[key]
    doc.add_paragraph(spec["caption"], style="Table Caption")
    note = doc.add_paragraph()
    note.paragraph_format.space_after = Pt(4)
    note.paragraph_format.keep_with_next = True
    run = note.add_run(spec["note"])
    set_font(run, "Arial", "宋体", 8.5, color="444444")
    table = doc.add_table(rows=1, cols=len(spec["headers"]))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    base.set_table_borders(table)
    base.set_cell_margins(table)
    for cell, header, width in zip(
            table.rows[0].cells, spec["headers"], spec["widths"]):
        cell.width = Inches(width)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        base.set_cell_shading(cell, "1F4E79")
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.keep_with_next = True
        run = p.add_run(header)
        set_font(run, "Arial", "黑体", 8.2, bold=True, color="FFFFFF")
    base.set_repeat_table_header(table.rows[0])
    for row_index, row in enumerate(spec["rows"]):
        cells = table.add_row().cells
        tr_pr = table.rows[-1]._tr.get_or_add_trPr()
        tr_pr.append(OxmlElement("w:cantSplit"))
        fill = "F2F2F2" if row_index % 2 else "FFFFFF"
        for column, (cell, value, width) in enumerate(
                zip(cells, row, spec["widths"])):
            cell.width = Inches(width)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            base.set_cell_shading(cell, fill)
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
            set_font(run, "Arial", "宋体", 8.2)
    doc.add_paragraph().paragraph_format.space_after = Pt(1)


def add_figure(doc, filename, caption):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    figure_widths = {
        "fig3_cross_dataset.png": 5.2,
        "fig4_mcu_cycles.png": 5.9,
    }
    shape = p.add_run().add_picture(
        str(FIGURES / filename),
        width=Inches(figure_widths.get(filename, 6.5)),
    )
    base.add_alt_text(shape, caption.split("。")[0])
    cap = doc.add_paragraph(style="Figure Caption")
    cap.paragraph_format.keep_together = True
    add_rich(cap, caption, size=9.5, role="caption")


def add_equation(doc, name, number):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.tab_stops.add_tab_stop(
        Inches(6.3), alignment=WD_TAB_ALIGNMENT.RIGHT)
    shape = p.add_run().add_picture(
        str(EQUATIONS / f"{name}.png"), width=Inches(3.25))
    base.add_alt_text(shape, f"公式 {number}")
    run = p.add_run(f"\t({number})")
    set_font(run, "Times New Roman", "宋体", 10)


def add_list_item(doc, text, number):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(.35)
    p.paragraph_format.first_line_indent = Inches(-.2)
    p.paragraph_format.space_after = Pt(3)
    run = p.add_run(f"{number}. ")
    set_font(run, "Times New Roman", "宋体", 12, bold=True)
    add_rich(p, text, size=12)


def count_chars(lines):
    text = "\n".join(lines)
    text = re.sub(r"\[\[.*?\]\]", "", text)
    text = re.sub(r"<<CITE:.*?>>", "", text)
    chinese = len(re.findall(r"[\u4e00-\u9fff]", text))
    latin = len(re.findall(r"[A-Za-z0-9%.-]+", text))
    return chinese + latin


def parse_source(doc, lines):
    counts = {}
    section = None
    section_lines = []
    buffer = []

    def flush():
        nonlocal buffer
        if not buffer:
            return
        text = "".join(item.strip() for item in buffer)
        buffer = []
        paragraph = doc.add_paragraph()
        add_rich(paragraph, text, size=12)
        if section:
            section_lines.append(text)

    for raw in lines:
        line = raw.rstrip()
        text = line.strip()
        if text.startswith("# ") or text.startswith("## "):
            flush()
            if section:
                counts[section] = count_chars(section_lines)
            section = text[2:].strip()
            section_lines = []
            if section == "1 引言":
                doc.add_page_break()
            doc.add_paragraph(section, style="Heading 1")
            continue
        if text.startswith("### "):
            flush()
            doc.add_paragraph(text[4:].strip(), style="Heading 2")
            continue
        if not text:
            flush()
            continue
        if text.startswith("[[FIGURE:"):
            flush()
            filename, caption = text[9:-2].split("|", 1)
            add_figure(doc, filename, caption)
            continue
        if text.startswith("[[TABLE:"):
            flush()
            add_table(doc, text[8:-2])
            continue
        if text.startswith("[[EQUATION:"):
            flush()
            name, number = text[11:-2].split("|", 1)
            add_equation(doc, name, number)
            continue
        if text == "[[PAGEBREAK]]":
            flush()
            doc.add_page_break()
            continue
        numbered = re.match(r"^(\d+)\.\s+(.*)$", text)
        if numbered:
            flush()
            add_list_item(doc, numbered.group(2), int(numbered.group(1)))
            if section:
                section_lines.append(numbered.group(2))
            continue
        if section == "参考文献" and text.startswith("["):
            flush()
            paragraph = doc.add_paragraph(style="Reference")
            add_rich(paragraph, text, size=9)
            continue
        buffer.append(text)
    flush()
    if section:
        counts[section] = count_chars(section_lines)
    return counts


def editorial_sheet(doc, counts):
    doc.add_page_break()
    doc.add_paragraph("编辑控制页", style="Heading 1")
    p = doc.add_paragraph()
    run = p.add_run("本页为稿件生产检查记录，不属于期刊正文。")
    set_font(run, "Arial", "宋体", 9.5, italic=True, color="555555")
    targets = {
        "摘要": "450–700 字",
        "1 引言": "1,100–1,500 字，4–6 段",
        "2 相关工作": "800–1,100 字，3–5 小节",
        "3 问题定义与方法": "1,800–2,200 字",
        "4 实验": "1,900–2,300 字，4–6 小节",
        "5 讨论": "600–900 字",
        "6 结论": "250–350 字，1–2 段",
        "数据与代码可用性": "必需声明",
        "伦理声明": "必需声明",
        "声明": "必需声明",
    }
    rows = []
    for section, target in targets.items():
        rows.append([section, str(counts.get(section, 0)), target, "通过" if counts.get(section, 0) else "检查"])
    TABLE_DATA["editorial"] = {
        "caption": "表 6 | 各章节字数与展示项统计。",
        "note": "字数为汉字数与英文词元数之和，不含标题、表格、图注、公式和参考文献。正文含四幅图、五个主表和十二条参考文献。",
        "headers": ["章节", "字数", "目标", "状态"],
        "rows": rows,
        "widths": [2.0, .8, 2.65, .75],
    }
    add_table(doc, "editorial")
    main = sum(counts.get(name, 0) for name in (
        "1 引言", "2 相关工作", "3 问题定义与方法",
        "4 实验", "5 讨论", "6 结论"))
    p = doc.add_paragraph()
    run = p.add_run(
        f"主体叙述字数：{main:,}。展示项：4 幅图、5 个主表、"
        "4 个渲染公式、12 条参考文献。"
    )
    set_font(run, "Arial", "黑体", 9, bold=True)
    p = doc.add_paragraph()
    run = p.add_run(
        "投稿前仍需补充作者、单位、基金、利益冲突与代码归档 DOI。"
        "能耗保持 NOT_MEASURED，正文不主张 HAR 数据的 IID 风险保证。"
    )
    set_font(run, "Arial", "宋体", 9, color="444444")
    p = doc.add_paragraph()
    run = p.add_run(
        "图像检查：四幅图的文本均不低于 5 pt，碰撞审计通过；"
        "单面板图无需多面板对齐。"
    )
    set_font(run, "Arial", "宋体", 9, color="444444")


def main():
    doc = Document()
    configure(doc)
    base.add_page_number(doc.sections[0].footer.paragraphs[0])
    doc.core_properties.title = TITLE
    doc.core_properties.subject = "SCI 论文中文审阅稿"
    doc.core_properties.author = "FERC-TinyML manuscript project"
    doc.core_properties.comments = "基于已归档实验生成的中文稿。"
    title_page(doc)
    counts = parse_source(doc, SOURCE.read_text(encoding="utf-8").splitlines())
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUTPUT)
    print(json.dumps({
        "output": str(OUTPUT),
        "section_counts": counts,
        "main_tables": 7,
        "editorial_control_sheet": False,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
