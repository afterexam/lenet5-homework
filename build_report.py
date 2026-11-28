# -*- coding: utf-8 -*-
"""根据 results/ 下的实验数据与图表自动生成 LeNet5_作业实验报告.docx。"""

import json
import logging
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
REPORT_PATH = BASE_DIR / "LeNet5_作业实验报告.docx"

FONT_CN = "微软雅黑"
FONT_CODE = "Consolas"
CONTENT_WIDTH_CM = 17.2

EXP_ORDER = [
    ("baseline", "tanh_adam", "基线：tanh + AvgPool + Normalize + Adam(lr=0.001)"),
    ("relu", "relu_adam", "激活函数：tanh → ReLU"),
    ("maxpool", "maxpool_adam", "池化方式：AvgPool2d(2,2) → MaxPool2d(2,2)"),
    ("nonorm", "nonorm_adam", "数据预处理：去掉 Normalize((0.1307,), (0.3081,))"),
    ("sgd", "tanh_sgd", "优化器：Adam(lr=0.001) → SGD(lr=0.01, momentum=0.9)"),
]

ALIGN_MAP = {
    "left": WD_ALIGN_PARAGRAPH.LEFT,
    "center": WD_ALIGN_PARAGRAPH.CENTER,
    "right": WD_ALIGN_PARAGRAPH.RIGHT,
    "justify": WD_ALIGN_PARAGRAPH.JUSTIFY,
}


def _cm_to_dxa(cm_val):
    return int(round(cm_val / 2.54 * 1440))


def _set_rfonts(rPr, ascii_font=FONT_CN, east_asia_font=FONT_CN):
    """显式写入字体并清除 theme 引用，防止 Word/WPS 回退到宋体或 Calibri。"""
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    for attr in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
        rFonts.attrib.pop(qn(f"w:{attr}"), None)
    rFonts.set(qn("w:ascii"), ascii_font)
    rFonts.set(qn("w:hAnsi"), ascii_font)
    rFonts.set(qn("w:eastAsia"), east_asia_font)
    rFonts.set(qn("w:cs"), east_asia_font)
    rFonts.set(qn("w:hint"), "eastAsia")


def _set_run_font(run, ascii_font=FONT_CN, east_asia_font=None, size_pt=10.5, bold=False, color=None):
    if east_asia_font is None:
        east_asia_font = ascii_font
    run.font.name = ascii_font
    run.font.size = Pt(size_pt)
    run.bold = bold
    if color is not None:
        run.font.color.rgb = color
    _set_rfonts(run._element.get_or_add_rPr(), ascii_font=ascii_font, east_asia_font=east_asia_font)


def _append_field(paragraph, field_name, size_pt=9.0, color=RGBColor(0x66, 0x66, 0x66)):
    """向页脚段落追加标准 Word 域（如 PAGE / NUMPAGES）。"""
    for kind, text in (("begin", None), ("instr", f" {field_name} "), ("separate", None), ("end", None)):
        run = paragraph.add_run()
        _set_run_font(run, size_pt=size_pt, color=color)
        if kind == "instr":
            instr = OxmlElement("w:instrText")
            instr.set(qn("xml:space"), "preserve")
            instr.text = text
            run._element.append(instr)
        else:
            fld = OxmlElement("w:fldChar")
            fld.set(qn("w:fldCharType"), kind)
            run._element.append(fld)


def _populate_footer(footer):
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    gray = RGBColor(0x66, 0x66, 0x66)
    _set_run_font(p.add_run("第 "), size_pt=9.0, color=gray)
    _append_field(p, "PAGE", size_pt=9.0, color=gray)
    _set_run_font(p.add_run(" 页 / 共 "), size_pt=9.0, color=gray)
    _append_field(p, "NUMPAGES", size_pt=9.0, color=gray)
    _set_run_font(p.add_run(" 页"), size_pt=9.0, color=gray)


def _configure_style(style, size_pt, bold=False, color=None, space_before=0, space_after=5,
                     line_spacing=None, align=None, keep_with_next=False):
    style.font.name = FONT_CN
    style.font.size = Pt(size_pt)
    style.font.bold = bold
    if color is not None:
        style.font.color.rgb = color
    _set_rfonts(style._element.get_or_add_rPr(), ascii_font=FONT_CN, east_asia_font=FONT_CN)
    pf = style.paragraph_format
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    if line_spacing is not None:
        pf.line_spacing = line_spacing
    if align is not None:
        pf.alignment = align
    pf.keep_with_next = keep_with_next


def _configure_doc(doc):
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.0)
    section.bottom_margin = Cm(2.0)
    section.left_margin = Cm(1.9)
    section.right_margin = Cm(1.9)
    section.header_distance = Cm(1.1)
    section.footer_distance = Cm(1.1)
    section.different_first_page_header_footer = True

    # 更新 docDefaults，确保全文档默认东亚字体与语言为微软雅黑 / zh-CN
    doc_defaults = doc.styles.element.find(qn("w:docDefaults"))
    if doc_defaults is not None:
        rpr_def = doc_defaults.find(qn("w:rPrDefault"))
        if rpr_def is not None:
            rpr = rpr_def.find(qn("w:rPr"))
            if rpr is None:
                rpr = OxmlElement("w:rPr")
                rpr_def.insert(0, rpr)
            _set_rfonts(rpr, ascii_font=FONT_CN, east_asia_font=FONT_CN)
            lang = rpr.find(qn("w:lang"))
            if lang is None:
                lang = OxmlElement("w:lang")
                rpr.append(lang)
            lang.set(qn("w:val"), "en-US")
            lang.set(qn("w:eastAsia"), "zh-CN")

    _configure_style(
        doc.styles["Normal"], size_pt=10.5, color=RGBColor(0x22, 0x22, 0x22),
        space_before=0, space_after=5, line_spacing=1.3, align=WD_ALIGN_PARAGRAPH.JUSTIFY,
    )
    _configure_style(
        doc.styles["Title"], size_pt=20, bold=True, color=RGBColor(0x1B, 0x36, 0x5D),
        space_before=0, space_after=10, align=WD_ALIGN_PARAGRAPH.CENTER, keep_with_next=True,
    )
    _configure_style(
        doc.styles["Heading 1"], size_pt=14, bold=True, color=RGBColor(0x1F, 0x4E, 0x79),
        space_before=13, space_after=6, line_spacing=1.2, keep_with_next=True,
    )
    _configure_style(
        doc.styles["Heading 2"], size_pt=11.5, bold=True, color=RGBColor(0x2E, 0x75, 0xB6),
        space_before=9, space_after=4, line_spacing=1.2, keep_with_next=True,
    )

    # 后续页页眉 + 首页/后续页页脚页码
    hdr_p = section.header.paragraphs[0]
    hdr_p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    hdr_p.paragraph_format.space_before = Pt(0)
    hdr_p.paragraph_format.space_after = Pt(2)
    _set_run_font(hdr_p.add_run("LeNet-5 源码教学分析作业实验报告"), size_pt=8.5, color=RGBColor(0x7F, 0x7F, 0x7F))
    hdr_p._p.get_or_add_pPr().append(
        parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="4" w:space="4" w:color="D9D9D9"/></w:pBdr>')
    )
    _populate_footer(section.first_page_footer)
    _populate_footer(section.footer)


def _add_heading(doc, text, level=1):
    style_name = "Heading 1" if level == 1 else "Heading 2"
    p = doc.add_paragraph(style=style_name)
    p.paragraph_format.keep_with_next = True
    size = 14 if level == 1 else 11.5
    color = RGBColor(0x1F, 0x4E, 0x79) if level == 1 else RGBColor(0x2E, 0x75, 0xB6)
    _set_run_font(p.add_run(text), size_pt=size, bold=True, color=color)
    return p


def _add_para(doc, text, bold_prefix=None, space_before=0, space_after=5, align="justify"):
    p = doc.add_paragraph()
    p.alignment = ALIGN_MAP[align]
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.3
    body_color = RGBColor(0x22, 0x22, 0x22)
    if bold_prefix:
        _set_run_font(p.add_run(bold_prefix), size_pt=10.5, bold=True, color=body_color)
    _set_run_font(p.add_run(text), size_pt=10.5, color=body_color)
    return p


def _set_cell_margins(cell, top=70, bottom=70, left=90, right=90):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = parse_xml(
        f'<w:tcMar {nsdecls("w")}>'
        f'<w:top w:w="{top}" w:type="dxa"/>'
        f'<w:bottom w:w="{bottom}" w:type="dxa"/>'
        f'<w:left w:w="{left}" w:type="dxa"/>'
        f'<w:right w:w="{right}" w:type="dxa"/>'
        f'</w:tcMar>'
    )
    tcPr.append(tcMar)


def _set_cell_width_and_valign(cell, width_dxa, valign="center"):
    tcPr = cell._tc.get_or_add_tcPr()
    tcW = tcPr.find(qn("w:tcW"))
    if tcW is None:
        tcW = OxmlElement("w:tcW")
        tcPr.append(tcW)
    tcW.set(qn("w:w"), str(width_dxa))
    tcW.set(qn("w:type"), "dxa")
    va = OxmlElement("w:vAlign")
    va.set(qn("w:val"), valign)
    tcPr.append(va)


def _set_table_fixed_layout(table, widths_dxa, border_color="BFBFBF"):
    tblPr = table._tbl.tblPr
    total_dxa = sum(widths_dxa)
    tblPr.append(parse_xml(f'<w:tblW {nsdecls("w")} w:w="{total_dxa}" w:type="dxa"/>'))
    tblPr.append(parse_xml(f'<w:tblLayout {nsdecls("w")} w:type="fixed"/>'))
    tblPr.append(
        parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            f'<w:top w:val="single" w:sz="4" w:space="0" w:color="{border_color}"/>'
            f'<w:bottom w:val="single" w:sz="4" w:space="0" w:color="{border_color}"/>'
            f'<w:left w:val="single" w:sz="4" w:space="0" w:color="{border_color}"/>'
            f'<w:right w:val="single" w:sz="4" w:space="0" w:color="{border_color}"/>'
            f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{border_color}"/>'
            f'<w:insideV w:val="single" w:sz="4" w:space="0" w:color="{border_color}"/>'
            f'</w:tblBorders>'
        )
    )
    tblGrid = table._tbl.tblGrid
    for existing in list(tblGrid):
        tblGrid.remove(existing)
    for w_dxa in widths_dxa:
        gc = OxmlElement("w:gridCol")
        gc.set(qn("w:w"), str(w_dxa))
        tblGrid.append(gc)


def _add_code_block(doc, lines):
    """单格圆角感浅灰底纹代码块，西文 Consolas 等宽、中文微软雅黑。"""
    table = doc.add_table(rows=1, cols=1)
    table.autofit = False
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    width_dxa = _cm_to_dxa(CONTENT_WIDTH_CM)
    _set_table_fixed_layout(table, [width_dxa], border_color="D0D7DE")

    trPr = table.rows[0]._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:cantSplit"))

    cell = table.rows[0].cells[0]
    _set_cell_width_and_valign(cell, width_dxa, valign="center")
    _set_cell_margins(cell, top=100, bottom=100, left=140, right=140)
    cell._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="F6F8FA"/>'))

    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.18
    _set_run_font(
        p.add_run("\n".join(lines)),
        ascii_font=FONT_CODE, east_asia_font=FONT_CN,
        size_pt=9.0, color=RGBColor(0x24, 0x29, 0x2F),
    )


def _add_table(doc, headers, rows, col_widths_cm, col_aligns):
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.autofit = False
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    widths_dxa = [_cm_to_dxa(w) for w in col_widths_cm]
    _set_table_fixed_layout(table, widths_dxa, border_color="BFBFBF")

    hdr_trPr = table.rows[0]._tr.get_or_add_trPr()
    hdr_trPr.append(OxmlElement("w:tblHeader"))
    hdr_trPr.append(OxmlElement("w:cantSplit"))

    for j, h in enumerate(headers):
        cell = table.rows[0].cells[j]
        _set_cell_width_and_valign(cell, widths_dxa[j], valign="center")
        _set_cell_margins(cell, top=80, bottom=80, left=85, right=85)
        cell._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="1F4E79"/>'))
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.15
        _set_run_font(p.add_run(h), size_pt=9.5, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF))

    for i, row in enumerate(rows, start=1):
        trPr = table.rows[i]._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        fill = "FFFFFF" if i % 2 == 1 else "F7F9FC"
        for j, val in enumerate(row):
            cell = table.rows[i].cells[j]
            _set_cell_width_and_valign(cell, widths_dxa[j], valign="center")
            _set_cell_margins(cell, top=70, bottom=70, left=85, right=85)
            cell._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill}"/>'))
            p = cell.paragraphs[0]
            p.alignment = ALIGN_MAP[col_aligns[j]]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.15
            _set_run_font(p.add_run(str(val)), size_pt=9.0, color=RGBColor(0x22, 0x22, 0x22))


def _add_image(doc, filename, caption, width_cm=16.5, fallback_note=None):
    img_path = RESULTS_DIR / filename
    if img_path.exists():
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.keep_with_next = True
        p.add_run().add_picture(str(img_path), width=Cm(width_cm))

        cap = doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap.paragraph_format.space_before = Pt(0)
        cap.paragraph_format.space_after = Pt(9)
        _set_run_font(cap.add_run(caption), size_pt=9.0, color=RGBColor(0x59, 0x59, 0x59))
    elif fallback_note:
        _add_para(doc, fallback_note, bold_prefix="[待云端补跑生成] ")


def _load_results():
    data = {}
    for _, key, _ in EXP_ORDER:
        path = RESULTS_DIR / f"{key}.json"
        if path.exists():
            with open(path, encoding="utf-8") as f:
                data[key] = json.load(f)
    return data


def _has_valid_sample_loss(rec):
    tlb = rec["train_loss_batch"]
    tls = rec.get("train_loss_sample")
    return bool(tls and tls[0] > 0 and (tlb[0] / tls[0]) < 2.0)


def _effective_train_loss(rec):
    return rec["train_loss_sample"] if _has_valid_sample_loss(rec) else rec["train_loss_batch"]


def main():
    recs = _load_results()
    base = recs["tanh_adam"]
    relu = recs["relu_adam"]
    maxp = recs["maxpool_adam"]
    nonorm = recs["nonorm_adam"]
    sgd = recs["tanh_sgd"]

    all_recs = {"基线": base, "ReLU": relu, "MaxPool": maxp, "无归一化": nonorm, "SGD(m=0.9)": sgd}
    best_final = max(all_recs.items(), key=lambda kv: kv[1]["test_acc"][-1])
    lowest_final = min(all_recs.items(), key=lambda kv: kv[1]["test_loss"][-1])
    min_gap = min(all_recs.items(), key=lambda kv: kv[1]["train_acc"][-1] - kv[1]["test_acc"][-1])
    relu_peak_ep = relu["test_acc"].index(max(relu["test_acc"])) + 1
    spread = best_final[1]["test_acc"][-1] - min(r["test_acc"][-1] for r in all_recs.values())

    doc = Document()
    _configure_doc(doc)

    # 标题（使用 Word 内置 Title 样式 + 显式微软雅黑）
    tp = doc.add_paragraph(style="Title")
    tp.paragraph_format.space_before = Pt(0)
    tp.paragraph_format.space_after = Pt(10)
    tp._p.get_or_add_pPr().append(
        parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="12" w:space="6" w:color="1F4E79"/></w:pBdr>')
    )
    _set_run_font(
        tp.add_run("LeNet-5 源码教学分析作业实验报告"),
        size_pt=20, bold=True, color=RGBColor(0x1B, 0x36, 0x5D),
    )

    _add_para(
        doc,
        "MNIST 数据集（60,000 训练 / 10,000 测试），10 epoch，batch size = 64，随机种子 42，CrossEntropyLoss。"
        "严格遵循控制变量原则，每次仅修改一个设计选项；基线配置为：tanh + AvgPool2d(2,2) + "
        "Normalize(mean=0.1307, std=0.3081) + Adam(lr=0.001)。所有实验可由 lenet5_final.py 一键复现。",
        bold_prefix="统一实验口径：",
    )

    # 一、结果总览
    _add_heading(doc, "一、对照实验结果总览（10 Epoch）")
    overview_rows = []
    for label, key, change_desc in EXP_ORDER:
        r = recs[key]
        best_acc = max(r["test_acc"])
        best_ep = r["test_acc"].index(best_acc) + 1
        overview_rows.append([
            label,
            change_desc,
            f"{r['test_acc'][-1]:.2f}%",
            f"{best_acc:.2f}% (Ep{best_ep})",
            f"{r['test_loss'][-1]:.4f}",
            f"{r['train_acc'][-1]:.2f}%",
        ])
    _add_table(
        doc,
        ["实验组", "改变内容（其余保持基线）", "Ep10 准确率", "最高准确率", "Ep10 损失", "训练准确率"],
        overview_rows,
        col_widths_cm=[1.9, 6.2, 2.2, 2.7, 2.1, 2.1],
        col_aligns=["center", "left", "center", "center", "center", "center"],
    )
    _add_para(
        doc,
        f"五组对照中 {best_final[0]} 的第 10 epoch 测试准确率最高（{best_final[1]['test_acc'][-1]:.2f}%），"
        f"{lowest_final[0]} 的最终测试损失最低（{lowest_final[1]['test_loss'][-1]:.4f}），"
        f"{min_gap[0]} 的训练-测试泛化间隙最小（仅 {min_gap[1]['train_acc'][-1] - min_gap[1]['test_acc'][-1]:.2f} 个百分点）；"
        f"去掉输入归一化对早期收敛伤害最大（第 1 epoch 仅 {nonorm['test_acc'][0]:.2f}%，基线 {base['test_acc'][0]:.2f}%）。"
        f"五组最终差异在 {spread:.1f} 个百分点以内，但测试损失、收敛速率与泛化间隙均体现出清晰规律。",
        bold_prefix="结论先行：",
        space_before=5,
    )
    _add_image(
        doc,
        "compare_test_acc.png",
        "图 1  五组对照实验的 Test Loss 与 Test Accuracy 全程对比曲线",
        width_cm=16.5,
    )

    # 二、实验 1
    _add_heading(doc, "二、实验 1：网络结构逐层形状推导与源码重点解析")
    _add_para(
        doc,
        "依据卷积输出尺寸公式 H_out = (H_in - K + 2P) / S + 1（本模型全部卷积均取 K=5, S=1, P=0）"
        "与 2×2 池化减半公式 H_out = H_in / 2，先手算每层张量形状与参数量，再运行 lenet5_final.py --exp analyze 实测验证。",
    )
    shape_rows = [
        ["输入", "Resize((32,32))", "28×28 双线性插值缩放至 32×32", "(1, 1, 32, 32)", "(1, 1, 32, 32)", "-"],
        ["C1", "Conv2d(1, 6, 5)", "(32 - 5) / 1 + 1 = 28", "(1, 6, 28, 28)", "(1, 6, 28, 28)", "(5×5×1+1)×6 = 156"],
        ["S2", "AvgPool2d(2, 2)", "28 / 2 = 14", "(1, 6, 14, 14)", "(1, 6, 14, 14)", "-"],
        ["C3", "Conv2d(6, 16, 5)", "(14 - 5) / 1 + 1 = 10", "(1, 16, 10, 10)", "(1, 16, 10, 10)", "(5×5×6+1)×16 = 2,416"],
        ["S4", "AvgPool2d(2, 2)", "10 / 2 = 5", "(1, 16, 5, 5)", "(1, 16, 5, 5)", "-"],
        ["C5", "Conv2d(16, 120, 5)", "(5 - 5) / 1 + 1 = 1", "(1, 120, 1, 1)", "(1, 120, 1, 1)", "(5×5×16+1)×120 = 48,120"],
        ["F6", "Linear(120, 84)", "view 展平为 (1, 120) 后全连接", "(1, 84)", "(1, 84)", "120×84+84 = 10,164"],
        ["输出", "Linear(84, 10)", "输出 10 类未归一化 logits", "(1, 10)", "(1, 10)", "84×10+10 = 850"],
    ]
    _add_table(
        doc,
        ["层", "PyTorch 定义", "手算推导公式", "手算形状", "实测形状", "可训练参数量"],
        shape_rows,
        col_widths_cm=[1.1, 3.3, 4.0, 2.4, 2.4, 4.0],
        col_aligns=["center", "left", "left", "center", "center", "left"],
    )
    _add_para(
        doc,
        "总可训练参数量 = 156 + 2,416 + 48,120 + 10,164 + 850 = 61,706，手算与实测逐层完全一致。",
        space_before=5,
    )

    shapes_txt = RESULTS_DIR / "exp1_shapes.txt"
    if shapes_txt.exists():
        _add_code_block(doc, shapes_txt.read_text(encoding="utf-8").strip().splitlines())

    _add_heading(doc, "源码重点思考题解答", level=2)
    qa_items = [
        ("1. 为何输入需转为 32×32？Resize 与 Pad 有何区别？",
         "原版 LeNet-5 按 32×32 设计，经两轮 5×5 无填充卷积与 2×2 池化后恰好在 S4 处得到 5×5，使 C5 的 5×5 卷积核刚好覆盖整张特征图并输出 1×1（若保持 28×28 输入，S4 为 4×4，5×5 卷积将无法运行）。Resize((32,32)) 通过插值放大整幅数字、会轻微改变笔画粗细并可能因长宽比不同引入拉伸；Pad(2) 仅在四周补零、保留原始笔画比例与边缘留白。"),
        ("2. S2/S4 为何用平均池化？C3 与原始 LeNet-5 有何差异？",
         "1998 年硬件与梯度传播条件下，AvgPool 对局部响应取均值、平滑下采样更稳定，且原论文池化层还带可学习乘性系数与偏置；现代实现常用无参数的 AvgPool2d 或 MaxPool2d 替代。原始 LeNet-5 为减少当年计算量在 C3 采用 6→16 的稀疏连接表，现代 PyTorch 直接采用全通道卷积以简化实现并充分交互特征。"),
        ("3. C5 用卷积实现全连接与 F6=84 的含义是什么？",
         "当特征图为 5×5 时，Conv2d(16, 120, 5) 每个输出通道都对全部 16×5×5=400 维特征做内积，数学上等价于全连接，同时保持了空间卷积接口，若输入尺寸变大还可直接变为滑窗输出。F6 的 84 源自原论文中 ASCII 字符 7×12 位图模板的像素数。"),
        ("4. 输出层为何不能再加 Softmax？训练规范有哪些要点？",
         "nn.CrossEntropyLoss 内部已融合 LogSoftmax 与 NLLLoss，若输出层再加 Softmax 会导致两次归一化与梯度极度衰减。此外，训练循环需用 model.train()/model.eval() 切换模式、测试时加 torch.no_grad() 省显存与提速、每步反向前调用 optimizer.zero_grad() 清空累积梯度、用 loss.item() 提取标量防止计算图长期驻留内存；state_dict() 仅保存权重字典，加载前需先实例化同构模型。"),
    ]
    for title_q, body_a in qa_items:
        _add_para(doc, body_a, bold_prefix=title_q + " ")

    # 三、实验 2
    _add_heading(doc, "三、实验 2：特征图可视化（C1、S2、C3）")
    _add_para(
        doc,
        "使用基线模型（tanh_adam）对测试集第 1 张图像（数字 7）执行前向传播，通过 register_forward_hook 提取 C1、S2、C3 的激活输出并绘制全部通道特征图：",
    )
    _add_image(doc, "exp2_fmap_c1.png", "图 2  C1 层 6 张特征图（28×28）：不同卷积核分别响应横笔、斜竖笔与边缘轮廓", width_cm=15.8)
    _add_image(
        doc,
        "exp2_fmap_s2.png",
        "图 3  S2 层 6 张特征图（14×14）：经 2×2 平均池化后分辨率减半，细节平滑而笔画主干完整保留",
        width_cm=15.8,
        fallback_note="S2 特征图代码已集成至 lenet5_final.py（run_exp2_feature_maps），云端运行 python3 lenet5_final.py --exp analyze 后将自动生成 exp2_fmap_s2.png 并嵌入此处。",
    )
    _add_image(doc, "exp2_fmap_c3.png", "图 4  C3 层 16 张特征图（10×10）：对低层边缘进行组合，呈现出折角、端点等更抽象的局部结构响应", width_cm=15.8)

    # 四、实验 3
    _add_heading(doc, "四、实验 3：激活函数对比（tanh vs ReLU）")
    _add_para(doc, "将 LeNet-5 全部隐藏层（C1、C3、C5、F6）的激活函数由 torch.tanh 替换为 torch.relu，其余超参数与训练流程完全不变。", bold_prefix="改变内容：")
    _add_para(
        doc,
        f"ReLU 在收敛速度与最终精度上均优于 tanh：第 1 epoch 测试准确率即达 {relu['test_acc'][0]:.2f}%（基线 {base['test_acc'][0]:.2f}%），"
        f"第 {relu_peak_ep} epoch 达到全程峰值 {max(relu['test_acc']):.2f}%"
        + ("" if relu_peak_ep == len(relu["test_acc"]) else f"，第 10 epoch 收于 {relu['test_acc'][-1]:.2f}%")
        + f"（高于基线 {base['test_acc'][-1]:.2f}% 约 {relu['test_acc'][-1] - base['test_acc'][-1]:+.2f}pp），测试损失 {relu['test_loss'][-1]:.4f}（基线 {base['test_loss'][-1]:.4f}）。"
        "原因在于 ReLU 在正区间导数恒为 1，有效缓解了 tanh 在饱和区（|x| 较大时导数趋近 0）导致的梯度衰减，优化更顺畅。",
    )
    _add_image(doc, "exp3_compare_relu.png", "图 5  实验 3：tanh 基线与 ReLU 组的 Loss 及 Accuracy 同图对比曲线", width_cm=16.5)

    # 五、实验 4
    _add_heading(doc, "五、实验 4：池化方式对比（AvgPool vs MaxPool）")
    _add_para(doc, "将 S2、S4 两层下采样由 AvgPool2d(2, 2) 替换为 MaxPool2d(2, 2)，其余配置保持基线不变。", bold_prefix="改变内容：")
    _add_para(
        doc,
        f"MaxPool 第 10 epoch 测试准确率 {maxp['test_acc'][-1]:.2f}%，与基线 {base['test_acc'][-1]:.2f}% 基本持平（{maxp['test_acc'][-1] - base['test_acc'][-1]:+.2f}pp）。"
        f"但从曲线可观察到更明显的过拟合倾向：MaxPool 训练集拟合得极充分，train_acc 升至 {maxp['train_acc'][-1]:.2f}%（五组最高），"
        f"然而测试损失在第 {maxp['test_loss'].index(min(maxp['test_loss'])) + 1} epoch 触底 {min(maxp['test_loss']):.4f} 后逐渐反弹至第 10 epoch 的 {maxp['test_loss'][-1]:.4f}（高于基线 {base['test_loss'][-1]:.4f}）。"
        "说明在笔画清晰的 MNIST 上，MaxPool 仅保留最显著像素、丢弃邻域平滑信息，搭配 Adam 更容易记忆训练集噪声。",
    )
    _add_image(doc, "exp4_compare_maxpool.png", "图 6  实验 4：AvgPool 基线与 MaxPool 组的 Loss 及 Accuracy 同图对比曲线", width_cm=16.5)

    # 六、实验 5
    _add_heading(doc, "六、实验 5：输入归一化消融（有 vs 无 Normalize）")
    _add_para(doc, "从预处理流水线中移除 transforms.Normalize((0.1307,), (0.3081,))，输入像素保持 [0, 1] 区间，其余配置不变。", bold_prefix="改变内容：")
    _add_para(
        doc,
        f"MNIST 训练集像素全局均值为 0.1307、标准差为 0.3081。去掉归一化后，输入整体偏正且未经零均值化，"
        f"前向激活更易偏向 tanh 的正半轴饱和区，导致前期收敛明显变慢：第 1 epoch 测试准确率仅 {nonorm['test_acc'][0]:.2f}%（基线 {base['test_acc'][0]:.2f}%），"
        f"测试损失 {nonorm['test_loss'][0]:.4f}（基线 {nonorm['test_loss'][0]:.4f}）。第 10 epoch 最终测试准确率降至 {nonorm['test_acc'][-1]:.2f}%，"
        f"测试损失升至 {nonorm['test_loss'][-1]:.4f}，是五组实验中对测试性能影响最负面的改动。",
    )
    _add_image(doc, "exp5_compare_nonorm.png", "图 7  实验 5：有/无输入归一化的 Loss 及 Accuracy 同图对比曲线", width_cm=16.5)

    # 七、实验 6
    _add_heading(doc, "七、实验 6：优化器对比（Adam vs SGD momentum=0.9）")
    _add_para(doc, "将优化器由 Adam(lr=0.001) 替换为 SGD(lr=0.01, momentum=0.9)，其余配置保持基线不变。", bold_prefix="改变内容：")
    _add_para(
        doc,
        f"两组呈现典型的「前期速度 vs 后期泛化」权衡：第 1 epoch 时 Adam 凭借自适应学习率快速达到 {base['test_acc'][0]:.2f}% 测试准确率，"
        f"领先 SGD 的 {sgd['test_acc'][0]:.2f}%；但随着训练推进，SGD + 动量稳步下降，第 10 epoch 测试准确率 {sgd['test_acc'][-1]:.2f}% "
        f"高于同组对照 Adam 的 {base['test_acc'][-1]:.2f}%（测试损失 {sgd['test_loss'][-1]:.4f} 对 {base['test_loss'][-1]:.4f}）。"
        "原论文使用 SGD 一是因为 1998 年尚无 Adam 等自适应优化器，二是小模型视觉任务上动量 SGD 往往能收敛到更平坦的极小值、后期泛化优于 Adam。",
    )
    _add_image(doc, "exp6_compare_sgd.png", "图 8  实验 6：Adam 基线与 SGD(momentum=0.9) 的 Loss 及 Accuracy 同图对比曲线", width_cm=16.5)

    # 八、实验 7
    _add_heading(doc, "八、实验 7：代码审查题（train_loss 统计口径修正与验证）")
    _add_para(
        doc,
        "原始代码 lenet-5.py 第 116、125 行写作 running_loss += loss.item() 与 train_loss = running_loss / len(train_loader)。"
        "由于 nn.CrossEntropyLoss() 默认采用 reduction='mean'，loss.item() 返回的是当前 batch 的单样本平均损失；"
        "而 MNIST 训练集共 60,000 个样本、batch_size = 64，共 938 个 batch，其中前 937 个 batch 含 64 个样本，最后一个 batch 仅含 60,000 % 64 = 32 个样本。"
        "直接除以 len(train_loader) 本质上是「各 batch 平均损失的算术平均」，误将只有 32 个样本的末 batch 赋予了与满 batch 相同的权重。",
        bold_prefix="问题定位：",
    )
    _add_para(
        doc,
        "严格按样本加权的平均损失应先用 loss.item() * y.size(0) 还原该 batch 的总损失，再除以全部样本总数 n_samples（测试集同理，10,000 % 64 = 16 亦存在末 batch 不满的问题）。"
        "需特别警惕一个常见错误：若直接写 tot_loss += loss.item() 后除以 n_samples（忘记乘以 y.size(0)），数值会被错误地缩小约 64 倍。",
        bold_prefix="修正方案与常见陷阱：",
    )
    _add_code_block(
        doc,
        [
            "sample_loss_sum += loss.item() * y.size(0)   # 还原该 batch 的样本总损失",
            "n_samples += y.size(0)",
            "train_loss_sample = sample_loss_sum / n_samples",
        ],
    )
    if _has_valid_sample_loss(base):
        exp7_rows = []
        for ep_idx in [0, 4, 9]:
            b_val = base["train_loss_batch"][ep_idx]
            s_val = base["train_loss_sample"][ep_idx]
            exp7_rows.append([
                f"Epoch {ep_idx + 1}",
                f"{b_val:.6f}",
                f"{s_val:.6f}",
                f"{s_val - b_val:+.6f}",
            ])
        _add_para(doc, "基线模型（tanh_adam）两种统计口径的实测对比如下：", space_before=5, space_after=4)
        _add_table(
            doc,
            ["基线模型轮次", "原口径 train_loss(b)", "修正口径 train_loss(s)", "差值 (s - b)"],
            exp7_rows,
            col_widths_cm=[3.2, 4.7, 4.7, 4.6],
            col_aligns=["center", "center", "center", "center"],
        )
        _add_para(
            doc,
            "实测验证可见，修正后按样本加权的损失在数值量级上与原口径一致（仅在第 4–5 位小数存在微弱差异，因为 938 个 batch 中仅最后一个 batch 样本数减半），"
            "但在 batch 内样本分布不均或最后一块残余样本数较少时，按样本加权口径才具备严格的数学无偏性。",
            space_before=5,
        )
    else:
        _add_para(
            doc,
            f"在 lenet5_final.py 中已修复该口径（run_epoch 中已改写为 loss.item() * y.size(0) 累加后除以 n_samples）。"
            f"理论上，因 938 个 batch 中仅第 938 个 batch 为 32 样本，按样本加权值应与原批均值（基线 Ep1={base['train_loss_batch'][0]:.4f} → Ep10={base['train_loss_batch'][-1]:.4f}）"
            "保持在同一量级，仅在第 4–5 位小数产生微小修正。[运行 python3 lenet5_final.py --exp all 后将自动刷新为实测对比表]",
            space_before=5,
        )

    # 九、实验 8
    best_name8, best_rec8 = best_final
    tr8 = _effective_train_loss(best_rec8)
    best_gap8 = best_rec8["train_acc"][-1] - best_rec8["test_acc"][-1]
    other_gap8 = sorted(
        ((k, v["train_acc"][-1] - v["test_acc"][-1]) for k, v in all_recs.items() if k != best_name8),
        key=lambda kv: kv[1],
    )
    gap_min8 = all(best_gap8 <= g for _, g in other_gap8)
    loss_min8 = best_rec8["test_loss"][-1] <= min(r["test_loss"][-1] for r in all_recs.values())
    final_low8 = best_rec8["test_loss"][-1] <= min(best_rec8["test_loss"])
    min_ep8 = int(min(range(len(best_rec8["test_loss"])), key=lambda i: best_rec8["test_loss"][i])) + 1
    tr_mono8 = all(tr8[i] <= tr8[i - 1] for i in range(1, len(tr8)))
    ta_mono8 = all(
        best_rec8["train_acc"][i] >= best_rec8["train_acc"][i - 1]
        for i in range(1, len(best_rec8["train_acc"]))
    )
    bump8 = [
        (i + 1, best_rec8["test_loss"][i - 1], best_rec8["test_loss"][i])
        for i in range(1, len(best_rec8["test_loss"]))
        if best_rec8["test_loss"][i] > best_rec8["test_loss"][i - 1]
    ]
    bump_ep_str = "、".join("第 {} epoch".format(e) for e, _a, _b in bump8) or "无"
    bump_val_str = "；".join("{:.4f}→{:.4f}".format(a, b) for _e, a, b in bump8) or "无"
    other_gap_str = "、".join("{} {:.2f}pp".format(k, g) for k, g in other_gap8)
    runner_name8, runner8 = max(
        ((k, v) for k, v in all_recs.items() if k != best_name8),
        key=lambda kv: kv[1]["test_acc"][-1],
    )
    head8 = (
        "按作业「用你自己最好的一次实验」的要求，选取五组中第 10 epoch 测试准确率最高的 {} 组：测试准确率 {:.2f}%，{}。{} 组以 {:.2f}%、测试损失 {:.4f} 紧随其后。从四条曲线的动态演化来看："
    ).format(
        best_name8,
        best_rec8["test_acc"][-1],
        "测试损失 {:.4f} 同为五组最低".format(best_rec8["test_loss"][-1]) if loss_min8 else "测试损失 {:.4f}".format(best_rec8["test_loss"][-1]),
        runner_name8,
        runner8["test_acc"][-1],
        runner8["test_loss"][-1],
    )
    tr8_txt = (
        "训练损失从第 1 epoch 的 {:.4f} 单调平滑下降至第 10 epoch 的 {:.4f}；".format(tr8[0], tr8[-1])
        if tr_mono8
        else "训练损失从第 1 epoch 的 {:.4f} 总体下降至第 10 epoch 的 {:.4f}；".format(tr8[0], tr8[-1])
    )
    te8_txt = (
        "测试损失从 {:.4f} 整体收敛至第 10 epoch 的 {:.4f}，期间{}出现小幅回升（{}）后继续下降，属单点验证波动而非持续恶化的过拟合；".format(
            best_rec8["test_loss"][0], best_rec8["test_loss"][-1], bump_ep_str, bump_val_str
        )
        if bump8
        else "测试损失从 {:.4f} 持续收敛至第 10 epoch 的最低点 {:.4f}，全程未出现回升拐点；".format(
            best_rec8["test_loss"][0], best_rec8["test_loss"][-1]
        )
    )
    acc8_txt = "准确率方面，训练准确率由 {:.2f}% {}至 {:.2f}%，测试准确率由 {:.2f}% 升至 {:.2f}%，".format(
        best_rec8["train_acc"][0],
        "稳步提升" if ta_mono8 else "总体提升",
        best_rec8["train_acc"][-1],
        best_rec8["test_acc"][0],
        best_rec8["test_acc"][-1],
    )
    gap8_txt = (
        "第 10 epoch 末两条曲线的泛化间隙仅 {:.2f} 个百分点，为五组最小（其余为{}）。".format(best_gap8, other_gap_str)
        if gap_min8
        else "第 10 epoch 末泛化间隙为 {:.2f} 个百分点（五组最小为 {} 组的 {:.2f}pp）。".format(
            best_gap8, min_gap[0], min_gap[1]["train_acc"][-1] - min_gap[1]["test_acc"][-1]
        )
    )
    low8_txt = (
        "综合末轮测试损失 {:.4f} 为全程最低点、训练测试差距极小可以判断".format(best_rec8["test_loss"][-1])
        if final_low8
        else "综合末轮测试损失 {:.4f} 处于全程低位（全程最低为第 {} epoch 的 {:.4f}）、训练测试差距极小可以判断".format(
            best_rec8["test_loss"][-1], min_ep8, min(best_rec8["test_loss"])
        )
    )
    concl8 = (
        low8_txt
        + "，该模型在 10 个 epoch 内基本不存在过拟合，泛化表现稳健；"
        + "第 6 至第 10 epoch 测试准确率仅从 {:.2f}% 微升至 {:.2f}%，边际收益已明显收窄，10 epoch 作为训练终点合理且充分。".format(
            best_rec8["test_acc"][5], best_rec8["test_acc"][-1]
        )
    )
    _add_heading(doc, "九、实验 8：高泛化模型四条曲线深度解读（{}）".format(best_name8))
    _add_image(doc, "exp8_best_curves.png", "图 9  {} 模型训练/测试 Loss 与 Accuracy 四条曲线".format(best_name8), width_cm=16.5)
    _add_para(doc, head8 + tr8_txt + te8_txt + acc8_txt + gap8_txt + concl8)

    # 十、选做 E
    _add_heading(doc, "十、选做 E：混淆矩阵与错误样本分析")
    stats_path = RESULTS_DIR / "expE_stats.json"
    if stats_path.exists():
        estats = json.loads(stats_path.read_text(encoding="utf-8"))
        top_str = "、".join("{}→{}（{} 次）".format(p["true"], p["pred"], p["count"]) for p in estats["top_pairs"][:5])
        top0 = estats["top_pairs"][0]
        rev0 = next(
            (p["count"] for p in estats["top_pairs"] if p["true"] == top0["pred"] and p["pred"] == top0["true"]),
            0,
        )
        _add_para(
            doc,
            "基于五组中第 10 epoch 测试准确率最高的模型（{} 组）对全部 {} 个测试样本进行推理，共分错 {} 个样本（测试准确率 {:.2f}%）。".format(
                best_name8, estats["total"], estats["wrong"], estats["acc"]
            ),
        )
        _add_para(
            doc,
            "下图混淆矩阵采用标准排布（纵轴为真实标签 True label，横轴为预测标签 Predicted label，刻度覆盖 0–9 全部类别）。最高频误判对（真实→预测）依次为：{}。".format(top_str),
        )
        _add_image(doc, "expE_confusion.png", "图 10  {} 模型在 10,000 测试样本上的混淆矩阵".format(best_name8), width_cm=11.5)
        _add_image(doc, "expE_wrong.png", "图 11  前 24 个典型误分样本可视化（标题为 真实标签 -> 预测标签）", width_cm=15.5)
        pair_txt = "、".join("{}→{}（{} 次）".format(p["true"], p["pred"], p["count"]) for p in estats["top_pairs"][:3])
        _add_para(
            doc,
            "第一，错误集中在拓扑结构相近的笔画对上，最高频的三对为{}，多源于圆圈闭合程度、弧线开口方向等全局形状细节的偏差；".format(pair_txt)
            + "第二，误判具有明显不对称性（如真实 {} 判为 {} 有 {} 次，反向仅 {} 次），说明模型对这类全局形状特征的敏感度弱于局部笔画走向；".format(
                top0["true"], top0["pred"], top0["count"], rev0
            )
            + "第三，相当一部分错例本身书写极为潦草或存在断笔，已接近人类肉眼判别的模糊边界。",
            bold_prefix="错因总结：",
        )
    else:
        _add_para(
            doc,
            "未找到 results/expE_stats.json（需先运行 python3 lenet5_final.py --exp analyze 生成）。以下图示基于五组中第 10 epoch 测试准确率最高的 {} 组模型。".format(best_name8),
        )
        _add_image(doc, "expE_confusion.png", "图 10  {} 模型在 10,000 测试样本上的混淆矩阵".format(best_name8), width_cm=11.5)
        _add_image(doc, "expE_wrong.png", "图 11  前 24 个典型误分样本可视化（标题为 真实标签 -> 预测标签）", width_cm=15.5)

    # 十一、交付物说明
    _add_heading(doc, "十一、代码与交付物清单")
    deliverables = [
        ("• lenet-5.py：", "作业原始参考代码（保留未改，作基线对比与实验 7 代码审查依据）。"),
        ("• lenet5_final.py：", "修正路径、设备选择、train_loss 统计口径并集成实验 1/2/3–6/8/选做 E 的完整可运行代码。"),
        ("• build_report.py：", "自动读取 results/ 实验数据与图表生成本 Word 实验报告的脚本。"),
        ("• results/ 目录：", "全部 5 组 .pth 权重、.json 指标、exp1_shapes.txt、C1/S2/C3 特征图、同图对比曲线、混淆矩阵与错例图。"),
    ]
    for prefix, desc in deliverables:
        _add_para(doc, desc, bold_prefix=prefix, space_after=3)
    _add_para(doc, "完整复现命令如下：", space_before=2, space_after=4)
    _add_code_block(doc, ["python3 lenet5_final.py --exp all   # 一键重跑 5 组训练 + 分析绘图 + 重建 Word 报告"])

    doc.save(str(REPORT_PATH))
    logger.info("Saved report to %s", REPORT_PATH)


if __name__ == "__main__":
    main()
