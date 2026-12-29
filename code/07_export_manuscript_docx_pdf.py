"""Step 7: Export polished Markdown manuscript to academic Word (.docx) & PDF (.pdf).

Formats `research—paper/manuscript_zh.md` following the course/university academic
typography standards (A4, 3cm margins, 华文中宋/黑体/宋体/Times New Roman,
1.5x line spacing, three-line academic tables with repeat header & anti-split,
real superscript citations, clean math typography, auto-updated TOC, and clean
document metadata), then converts to PDF via Microsoft Word COM.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT / "research—paper"
MD_PATH = PAPER_DIR / "manuscript_zh.md"
DOCX_PATH = PAPER_DIR / "manuscript_zh.docx"
PDF_PATH = PAPER_DIR / "manuscript_zh.pdf"


def set_run_fonts(run, east_asia: str = "宋体", ascii_font: str = "Times New Roman", size_pt: float = 12.0, bold: bool = False, italic: bool = False, color: tuple[int, int, int] | None = None):
    run.font.name = ascii_font
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    if color is not None:
        run.font.color.rgb = RGBColor(*color)
    rpr = run._r.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:ascii"), ascii_font)
    rfonts.set(qn("w:hAnsi"), ascii_font)
    rfonts.set(qn("w:eastAsia"), east_asia)
    rfonts.set(qn("w:cs"), ascii_font)


def set_page_setup(section):
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(3.0)
    section.bottom_margin = Cm(3.0)
    section.left_margin = Cm(3.0)
    section.right_margin = Cm(3.0)


def add_page_number_footer(section, restart_at: int | None = None):
    section.footer.is_linked_to_previous = False
    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)

    fld = parse_xml(
        f'<w:fldSimple {nsdecls("w")} w:instr="PAGE">'
        f'<w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:eastAsia="宋体"/>'
        f'<w:sz w:val="18"/><w:szCs w:val="18"/></w:rPr><w:t>1</w:t></w:r></w:fldSimple>'
    )
    p._p.append(fld)

    if restart_at is not None:
        sectPr = section._sectPr
        pgNumType = sectPr.find(qn("w:pgNumType"))
        if pgNumType is None:
            pgNumType = OxmlElement("w:pgNumType")
            sectPr.append(pgNumType)
        pgNumType.set(qn("w:start"), str(restart_at))


def clear_footer(section):
    section.footer.is_linked_to_previous = False
    p = section.footer.paragraphs[0]
    p.text = ""


def add_toc_field(doc: Document):
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)

    run = p.add_run()
    fldChar1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    instrText = parse_xml(r'<w:instrText %s xml:space="preserve"> TOC \o "1-2" \h \z \u </w:instrText>' % nsdecls("w"))
    fldChar2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
    fldChar3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    t = p.add_run("（目录将在打开 Word 后自动更新）")
    set_run_fonts(t, "宋体", "Times New Roman", 10.5)
    run2 = p.add_run()
    run2._r.append(fldChar3)


def format_math_inline(p, expr: str, size_pt: float, base_bold: bool, east_asia: str):
    """Render simple inline LaTeX math into clean Word runs with sup/sub/Unicode."""
    s = expr.strip()
    s = s.replace(r"\Delta", "Δ")
    s = s.replace(r"\times", "×")
    s = s.replace(r"\neq", "≠")
    s = s.replace(r"\le", "≤")
    s = s.replace(r"\ge", "≥")
    s = s.replace(r"\approx", "≈")
    s = s.replace(r"\pm", "±")
    s = s.replace(r"\min", "min")
    s = s.replace(r"\max", "max")
    s = s.replace(r"\in", "∈")
    s = s.replace(r"\mid", "|")
    s = s.replace(r"\dots", "…")
    s = s.replace(r"\{", "{").replace(r"\}", "}")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\s+", " ", s)

    # Tokenize superscripts ^{...} / ^x and subscripts _{...} / _x
    pattern = re.compile(r"(\^\{[^}]+\}|\^[A-Za-z0-9\-]+|_\{[^}]+\}|_[A-Za-z0-9]+)")
    pos = 0
    for m in pattern.finditer(s):
        if m.start() > pos:
            r = p.add_run(s[pos : m.start()])
            set_run_fonts(r, east_asia, "Times New Roman", size_pt, bold=base_bold, italic=False)
        tok = m.group(0)
        is_sup = tok.startswith("^")
        val = tok[2:-1] if tok[1] == "{" else tok[1:]
        r = p.add_run(val)
        set_run_fonts(r, east_asia, "Times New Roman", size_pt, bold=base_bold, italic=False)
        if is_sup:
            r.font.superscript = True
        else:
            r.font.subscript = True
        pos = m.end()
    if pos < len(s):
        r = p.add_run(s[pos:])
        set_run_fonts(r, east_asia, "Times New Roman", size_pt, bold=base_bold, italic=False)


INLINE_TOKEN = re.compile(
    r"(<sup>\[[^\]]+\]</sup>|\*\*[^*]+\*\*|`[^`]+`|\$[^$]+\$)"
)


def add_rich_runs(p, text: str, size_pt: float = 12.0, east_asia: str = "宋体", base_bold: bool = False, color: tuple[int, int, int] | None = None):
    text = text.replace(r"\|", "|")
    pos = 0
    for m in INLINE_TOKEN.finditer(text):
        if m.start() > pos:
            r = p.add_run(text[pos : m.start()])
            set_run_fonts(r, east_asia, "Times New Roman", size_pt, bold=base_bold, color=color)
        tok = m.group(0)
        if tok.startswith("<sup>"):
            inner = tok[5:-6]
            r = p.add_run(inner)
            set_run_fonts(r, east_asia, "Times New Roman", size_pt, bold=base_bold, color=color)
            r.font.superscript = True
        elif tok.startswith("**"):
            inner = tok[2:-2]
            add_rich_runs(p, inner, size_pt=size_pt, east_asia=east_asia, base_bold=True, color=color)
        elif tok.startswith("`"):
            inner = tok[1:-1]
            r = p.add_run(inner)
            set_run_fonts(r, east_asia, "Times New Roman", size_pt, bold=base_bold, color=color)
        elif tok.startswith("$"):
            format_math_inline(p, tok[1:-1], size_pt=size_pt, base_bold=base_bold, east_asia=east_asia)
        pos = m.end()
    if pos < len(text):
        r = p.add_run(text[pos:])
        set_run_fonts(r, east_asia, "Times New Roman", size_pt, bold=base_bold, color=color)


def set_cell_margins(cell, top=45, bottom=45, left=55, right=55):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = tcPr.find(qn("w:tcMar"))
    if tcMar is None:
        tcMar = OxmlElement("w:tcMar")
        tcPr.append(tcMar)
    for m, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = tcMar.find(qn(f"w:{m}"))
        if node is None:
            node = OxmlElement(f"w:{m}")
            tcMar.append(node)
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")


def set_table_borders_three_line(table):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
        '<w:bottom w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
        '<w:left w:val="none"/>'
        '<w:right w:val="none"/>'
        '<w:insideH w:val="none"/>'
        '<w:insideV w:val="none"/>'
        "</w:tblBorders>"
    )
    old = tblPr.find(qn("w:tblBorders"))
    if old is not None:
        tblPr.remove(old)
    tblPr.append(borders)


def set_row_bottom_border(row, sz: int = 6):
    for cell in row.cells:
        tcPr = cell._tc.get_or_add_tcPr()
        tcBorders = tcPr.find(qn("w:tcBorders"))
        if tcBorders is None:
            tcBorders = OxmlElement("w:tcBorders")
            tcPr.append(tcBorders)
        bottom = parse_xml(f'<w:bottom {nsdecls("w")} w:val="single" w:sz="{sz}" w:space="0" w:color="000000"/>')
        old = tcBorders.find(qn("w:bottom"))
        if old is not None:
            tcBorders.remove(old)
        tcBorders.append(bottom)


def set_row_top_border(row, sz: int = 4, color: str = "BFBFBF"):
    for cell in row.cells:
        tcPr = cell._tc.get_or_add_tcPr()
        tcBorders = tcPr.find(qn("w:tcBorders"))
        if tcBorders is None:
            tcBorders = OxmlElement("w:tcBorders")
            tcPr.append(tcBorders)
        top = parse_xml(f'<w:top {nsdecls("w")} w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>')
        old = tcBorders.find(qn("w:top"))
        if old is not None:
            tcBorders.remove(old)
        tcBorders.append(top)


def set_row_cant_split(row):
    trPr = row._tr.get_or_add_trPr()
    if trPr.find(qn("w:cantSplit")) is None:
        trPr.append(OxmlElement("w:cantSplit"))


def set_row_header(row):
    trPr = row._tr.get_or_add_trPr()
    if trPr.find(qn("w:tblHeader")) is None:
        trPr.append(OxmlElement("w:tblHeader"))


def get_table_layout(caption: str, ncols: int) -> tuple[list[float], float, bool]:
    """Return (col_widths_cm summing to 15.0, font_size_pt, keep_together_all_rows)."""
    if "表 3-1" in caption:
        return [4.2, 1.8, 1.7, 1.6, 1.7, 2.0, 2.0], 9.5, True
    if "表 3-2" in caption:
        return [2.7, 5.2, 7.1], 9.0, True
    if "表 3-3" in caption:
        return [2.5, 1.15, 1.15, 1.05, 1.1, 1.05, 1.85, 1.85, 1.65, 1.65], 7.8, True
    if "表 4-1" in caption:
        return [1.55, 3.70, 1.15, 1.15, 1.60, 2.65, 3.20], 8.1, True
    if "表 4-2" in caption:
        return [1.35, 2.55, 1.30, 1.05, 1.15, 1.30, 1.05, 1.15, 1.35, 2.75], 7.7, False
    if "表 4-3" in caption:
        return [2.2, 1.2, 2.1, 2.1, 2.2, 2.2, 3.0], 9.0, True
    if "表 4-4" in caption:
        return [2.35, 2.55, 1.45, 2.35, 2.35, 2.35, 1.6], 8.0, True
    if "表 C-1" in caption:
        return [1.60, 1.80, 2.00, 1.45, 1.20, 1.80, 1.65, 1.80, 1.70], 7.6, True
    if "表 C-2" in caption:
        return [1.6, 2.8, 1.6, 1.6, 1.6, 1.6, 2.1, 2.1], 7.6, True
    if "表 C-3" in caption:
        return [2.1, 3.1, 1.6, 1.6, 1.6, 1.8, 3.2], 7.8, True
    if "表 C-4" in caption:
        return [2.25, 2.10, 1.85, 1.85, 1.40, 1.85, 1.85, 1.85], 7.3, True
    w = round(15.0 / ncols, 2)
    return [w] * ncols, 9.0, True


def add_markdown_table(doc: Document, md_lines: list[str], caption: str):
    rows_raw = []
    aligns = []
    for i, ln in enumerate(md_lines):
        safe_ln = ln.strip().replace(r"\|", "\x00").strip("|")
        cells = [c.strip().replace("\x00", "|") for c in safe_ln.split("|")]
        if i == 1 and all(re.match(r"^:?-{2,}:?$", c) for c in cells):
            for c in cells:
                if c.startswith(":") and c.endswith(":"):
                    aligns.append(WD_ALIGN_PARAGRAPH.CENTER)
                elif c.endswith(":"):
                    aligns.append(WD_ALIGN_PARAGRAPH.RIGHT)
                else:
                    aligns.append(WD_ALIGN_PARAGRAPH.LEFT)
            continue
        rows_raw.append(cells)

    if not rows_raw:
        return
    nrows = len(rows_raw)
    ncols = len(rows_raw[0])
    if len(aligns) != ncols:
        aligns = [WD_ALIGN_PARAGRAPH.LEFT] + [WD_ALIGN_PARAGRAPH.CENTER] * (ncols - 1)

    widths_cm, font_pt, keep_whole = get_table_layout(caption, ncols)
    if len(widths_cm) != ncols:
        widths_cm = [round(15.0 / ncols, 2)] * ncols

    table = doc.add_table(rows=nrows, cols=ncols)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_table_borders_three_line(table)

    # Set fixed layout + exact tblW
    tblPr = table._tbl.tblPr
    tblLayout = parse_xml(f'<w:tblLayout {nsdecls("w")} w:type="fixed"/>')
    tblPr.append(tblLayout)

    for r_idx, r_data in enumerate(rows_raw):
        row = table.rows[r_idx]
        set_row_cant_split(row)
        if r_idx == 0:
            set_row_header(row)
            set_row_bottom_border(row, sz=6)
        # Subtle group separator line in multi-model / multi-split tables
        if r_idx > 1 and r_data[0] != "" and ("表 4-1" in caption or "表 4-2" in caption or "表 4-4" in caption):
            set_row_top_border(row, sz=4, color="CCCCCC")
        if r_idx == nrows - 1 and "表 4-3" in caption:
            set_row_top_border(row, sz=4, color="999999")

        for c_idx in range(ncols):
            val = r_data[c_idx] if c_idx < len(r_data) else ""
            cell = row.cells[c_idx]
            cell.width = Cm(widths_cm[c_idx])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            pad_lr = 30 if ncols >= 9 else 50
            if "表 4-1" in caption:
                pad_tb = 18
            elif "表 3-2" in caption or "表 3-3" in caption:
                pad_tb = 28
            else:
                pad_tb = 38
            set_cell_margins(cell, top=pad_tb, bottom=pad_tb, left=pad_lr, right=pad_lr)

            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.05 if "表 4-1" in caption else 1.12
            p.paragraph_format.first_line_indent = Pt(0)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if r_idx == 0 else aligns[c_idx]
            if keep_whole:
                # Keep all rows + trailing table note together
                p.paragraph_format.keep_with_next = True
            elif "表 4-2" in caption:
                # Keep header with first row, and keep each 7-row model block unbroken
                if r_idx == 0 or (r_idx >= 1 and (r_idx % 7) != 0):
                    p.paragraph_format.keep_with_next = True

            is_hdr = r_idx == 0
            add_rich_runs(
                p,
                val,
                size_pt=font_pt,
                east_asia="黑体" if is_hdr else "宋体",
                base_bold=is_hdr,
            )


def add_heading_1(doc: Document, text: str, page_break_before: bool = False):
    p = doc.add_paragraph(style="Heading 1")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_before = Pt(18)
    p.paragraph_format.space_after = Pt(12)
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.page_break_before = page_break_before
    r = p.add_run(text)
    set_run_fonts(r, "华文中宋", "Times New Roman", 22.0, bold=True, color=(0, 0, 0))
    return p


def add_heading_2(doc: Document, text: str):
    p = doc.add_paragraph(style="Heading 2")
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    set_run_fonts(r, "黑体", "Times New Roman", 15.0, bold=False, color=(0, 0, 0))
    return p


def add_heading_3(doc: Document, text: str):
    p = doc.add_paragraph(style="Heading 3")
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    set_run_fonts(r, "黑体", "Times New Roman", 12.0, bold=False, color=(0, 0, 0))
    return p


def add_body_para(doc: Document, text: str, first_indent_pt: float = 24.0):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.first_line_indent = Pt(first_indent_pt)
    add_rich_runs(p, text, size_pt=12.0, east_asia="宋体")
    return p


def add_table_note(doc: Document, text: str):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.25
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(8)
    p.paragraph_format.first_line_indent = Pt(0)
    add_rich_runs(p, text, size_pt=9.5, east_asia="宋体", color=(40, 40, 40))
    return p


def add_code_block(doc: Document, code_lines: list[str]):
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    cell = tbl.cell(0, 0)
    cell.width = Cm(15.0)
    tcPr = cell._tc.get_or_add_tcPr()
    tcPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="F7F7F7"/>'))
    tcPr.append(
        parse_xml(
            f'<w:tcBorders {nsdecls("w")}>'
            '<w:top w:val="single" w:sz="4" w:space="0" w:color="D9D9D9"/>'
            '<w:bottom w:val="single" w:sz="4" w:space="0" w:color="D9D9D9"/>'
            '<w:left w:val="single" w:sz="4" w:space="0" w:color="D9D9D9"/>'
            '<w:right w:val="single" w:sz="4" w:space="0" w:color="D9D9D9"/>'
            "</w:tcBorders>"
        )
    )
    set_cell_margins(cell, top=55, bottom=55, left=105, right=105)

    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.line_spacing = 1.03
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.first_line_indent = Pt(0)
    code_text = "\n".join(code_lines)
    r = p.add_run(code_text)
    set_run_fonts(r, "宋体", "Consolas", 8.2, bold=False, color=(30, 30, 30))

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(2)
    sp.paragraph_format.line_spacing = 1.0


def add_floating_watermark_behind(paragraph, img_path: Path, width_cm: float = 6.6, pos_y_cm: float = 1.65):
    """Insert an image anchored behind text, horizontally centered on the page."""
    run = paragraph.add_run()
    inline = run.add_picture(str(img_path), width=Cm(width_cm))
    # Grab the generated <wp:inline> and convert to <wp:anchor behindDoc="1">
    drawing = run._r.find(qn("w:drawing"))
    inline_el = drawing.find(qn("wp:inline"))
    cx = inline_el.find(qn("wp:extent")).get("cx")
    cy = inline_el.find(qn("wp:extent")).get("cy")
    docPr = inline_el.find(qn("wp:docPr"))
    graphic = inline_el.find(qn("a:graphic"))
    pos_y_emu = int(pos_y_cm * 360000)

    anchor = parse_xml(
        f'<wp:anchor {nsdecls("wp", "a", "r")} distT="0" distB="0" distL="0" distR="0" '
        f'simplePos="0" relativeHeight="251658240" behindDoc="1" locked="0" layoutInCell="1" allowOverlap="1">'
        f'<wp:simplePos x="0" y="0"/>'
        f'<wp:positionH relativeFrom="page"><wp:align>center</wp:align></wp:positionH>'
        f'<wp:positionV relativeFrom="page"><wp:posOffset>{pos_y_emu}</wp:posOffset></wp:positionV>'
        f'<wp:extent cx="{cx}" cy="{cy}"/>'
        f'<wp:effectExtent l="0" t="0" r="0" b="0"/>'
        f'<wp:wrapNone/>'
        f'</wp:anchor>'
    )
    anchor.append(docPr)
    cNv = OxmlElement("wp:cNvGraphicFramePr")
    anchor.append(cNv)
    anchor.append(graphic)
    drawing.remove(inline_el)
    drawing.append(anchor)


def build_cover_page(doc: Document, full_title: str):
    """Build the official SWUFE Undergraduate Course Paper cover page on a single Page 1."""
    emblem_path = PAPER_DIR / "swufe_emblem_watermark.png"

    p_uni = doc.add_paragraph()
    p_uni.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_uni.paragraph_format.space_before = Pt(14)
    p_uni.paragraph_format.space_after = Pt(28)
    p_uni.paragraph_format.line_spacing = 1.2
    if emblem_path.exists():
        add_floating_watermark_behind(p_uni, emblem_path, width_cm=6.8, pos_y_cm=1.55)
    r_uni = p_uni.add_run("西南财经大学本科考试")
    set_run_fonts(r_uni, "华文中宋", "Times New Roman", 26.0, bold=True)

    p_type = doc.add_paragraph()
    p_type.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_type.paragraph_format.space_before = Pt(6)
    p_type.paragraph_format.space_after = Pt(34)
    p_type.paragraph_format.line_spacing = 1.15
    r_type = p_type.add_run("课程论文")
    set_run_fonts(r_type, "黑体", "Times New Roman", 42.0, bold=True)

    # 7 official SWUFE cover fields (clean aligned 2-column table with bottom underlines)
    fields = [
        ("学年学期：", "2026-2027学年度第一学期", 14.0),
        ("课程名称：", "金融科技风险与监管", 14.5),
        ("论文题目：", full_title, 12.0),
        ("学生学号：", "42421008", 14.0),
        ("学生姓名：", "蒋鼎宣", 14.0),
        ("学    院：", "金融学院", 14.0),
        ("年级专业：", "2024级金融科技", 14.0),
    ]
    info_tbl = doc.add_table(rows=len(fields), cols=2)
    info_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    info_tbl.autofit = False
    tblPr = info_tbl._tbl.tblPr
    tblPr.append(parse_xml(f'<w:tblLayout {nsdecls("w")} w:type="fixed"/>'))

    for idx, (lab, val, val_sz) in enumerate(fields):
        row = info_tbl.rows[idx]
        set_row_cant_split(row)
        c0, c1 = row.cells[0], row.cells[1]
        c0.width = Cm(3.2)
        c1.width = Cm(10.0)
        c0.vertical_alignment = WD_ALIGN_VERTICAL.BOTTOM
        c1.vertical_alignment = WD_ALIGN_VERTICAL.BOTTOM
        pad_tb = 65 if idx != 2 else 55
        set_cell_margins(c0, top=pad_tb, bottom=40, left=20, right=40)
        set_cell_margins(c1, top=pad_tb, bottom=40, left=60, right=40)

        p0 = c0.paragraphs[0]
        p0.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        p0.paragraph_format.space_before = Pt(0)
        p0.paragraph_format.space_after = Pt(0)
        p0.paragraph_format.line_spacing = 1.2
        r0 = p0.add_run(lab)
        set_run_fonts(r0, "黑体", "Times New Roman", 15.0, bold=True)

        p1 = c1.paragraphs[0]
        p1.alignment = WD_ALIGN_PARAGRAPH.CENTER if val else WD_ALIGN_PARAGRAPH.LEFT
        p1.paragraph_format.space_before = Pt(0)
        p1.paragraph_format.space_after = Pt(0)
        p1.paragraph_format.line_spacing = 1.25
        r1 = p1.add_run(val if val else " ")
        set_run_fonts(r1, "宋体", "Times New Roman", val_sz, bold=False)

        tcPr = c1._tc.get_or_add_tcPr()
        tcPr.append(
            parse_xml(
                f'<w:tcBorders {nsdecls("w")}>'
                '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
                "</w:tcBorders>"
            )
        )

    # Small spacer before official grading box
    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(14)
    sp.paragraph_format.space_after = Pt(0)
    sp.paragraph_format.line_spacing = 1.0

    # Official 1x1 bordered grading box (评语 / 得分 / 评阅教师签字)
    grade_tbl = doc.add_table(rows=1, cols=1)
    grade_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    grade_tbl.autofit = False
    grade_tbl._tbl.tblPr.append(parse_xml(f'<w:tblLayout {nsdecls("w")} w:type="fixed"/>'))
    set_row_cant_split(grade_tbl.rows[0])
    gcell = grade_tbl.cell(0, 0)
    gcell.width = Cm(14.8)
    gtcPr = gcell._tc.get_or_add_tcPr()
    gtcPr.append(
        parse_xml(
            f'<w:tcBorders {nsdecls("w")}>'
            '<w:top w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
            '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
            '<w:left w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
            '<w:right w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
            "</w:tcBorders>"
        )
    )
    set_cell_margins(gcell, top=100, bottom=100, left=140, right=140)

    gp0 = gcell.paragraphs[0]
    gp0.alignment = WD_ALIGN_PARAGRAPH.LEFT
    gp0.paragraph_format.space_before = Pt(0)
    gp0.paragraph_format.space_after = Pt(0)
    gp0.paragraph_format.line_spacing = 1.35
    gr0 = gp0.add_run("评语：")
    set_run_fonts(gr0, "宋体", "Times New Roman", 12.0, bold=False)

    for _ in range(5):
        gp_blank = gcell.add_paragraph()
        gp_blank.paragraph_format.space_before = Pt(0)
        gp_blank.paragraph_format.space_after = Pt(0)
        gp_blank.paragraph_format.line_spacing = 1.35

    gp_score = gcell.add_paragraph()
    gp_score.alignment = WD_ALIGN_PARAGRAPH.LEFT
    gp_score.paragraph_format.space_before = Pt(0)
    gp_score.paragraph_format.space_after = Pt(4)
    gp_score.paragraph_format.line_spacing = 1.35
    gp_score.paragraph_format.left_indent = Cm(3.8)
    gr_s = gp_score.add_run("得  分：")
    set_run_fonts(gr_s, "黑体", "Times New Roman", 13.0, bold=True)

    gp_sign = gcell.add_paragraph()
    gp_sign.alignment = WD_ALIGN_PARAGRAPH.LEFT
    gp_sign.paragraph_format.space_before = Pt(0)
    gp_sign.paragraph_format.space_after = Pt(0)
    gp_sign.paragraph_format.line_spacing = 1.35
    gp_sign.paragraph_format.left_indent = Cm(3.2)
    gr_sg = gp_sign.add_run("评阅教师签字：               年     月")
    set_run_fonts(gr_sg, "黑体", "Times New Roman", 12.0, bold=True)


def parse_and_build():
    raw_lines = MD_PATH.read_text(encoding="utf-8").splitlines()
    title = raw_lines[0].lstrip("# ").strip()

    # Extract abstract & keywords block
    abs_lines = []
    kw_line = ""
    body_start_idx = 0
    in_abs = False
    for i, ln in enumerate(raw_lines[1:], start=1):
        s = ln.strip()
        if s == "## 摘要":
            in_abs = True
            continue
        if in_abs:
            if s.startswith("**关键词**"):
                kw_line = s
                in_abs = False
                continue
            if s and s != "---":
                abs_lines.append(s)
        if s.startswith("## 1．"):
            body_start_idx = i
            break

    doc = Document()

    # Clean document properties (zero leftover author/generator leakage)
    doc.core_properties.author = ""
    doc.core_properties.last_modified_by = ""
    doc.core_properties.comments = ""
    doc.core_properties.title = title
    doc.core_properties.subject = ""
    doc.core_properties.keywords = ""

    # Configure base Normal style & compact TOC styles so TOC fits cleanly on 1 page
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")

    for st_name, sz, bld, sp_b, sp_a in [
        ("TOC 1", 11.5, True, 3, 2),
        ("TOC 2", 11.0, False, 1, 1),
    ]:
        if st_name in doc.styles:
            st = doc.styles[st_name]
            st.font.name = "Times New Roman"
            st.font.size = Pt(sz)
            st.font.bold = bld
            st._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
            st.paragraph_format.line_spacing = 1.15
            st.paragraph_format.space_before = Pt(sp_b)
            st.paragraph_format.space_after = Pt(sp_a)

    # Section 1: Cover page (official SWUFE cover margins)
    set_page_setup(doc.sections[0])
    doc.sections[0].top_margin = Cm(2.0)
    doc.sections[0].bottom_margin = Cm(1.5)
    clear_footer(doc.sections[0])
    build_cover_page(doc, title)

    # Section 2: Abstract & Keywords
    sec_abs = doc.add_section(WD_SECTION.NEW_PAGE)
    set_page_setup(sec_abs)
    add_page_number_footer(sec_abs, restart_at=1)

    p_ah = doc.add_paragraph()
    p_ah.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_ah.paragraph_format.line_spacing = 1.5
    p_ah.paragraph_format.space_before = Pt(18)
    p_ah.paragraph_format.space_after = Pt(16)
    rah = p_ah.add_run("摘  要")
    set_run_fonts(rah, "华文中宋", "Times New Roman", 22.0, bold=True)

    for al in abs_lines:
        add_body_para(doc, al, first_indent_pt=24.0)

    if kw_line:
        p_kw = doc.add_paragraph()
        p_kw.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p_kw.paragraph_format.line_spacing = 1.5
        p_kw.paragraph_format.space_before = Pt(12)
        p_kw.paragraph_format.space_after = Pt(0)
        p_kw.paragraph_format.first_line_indent = Pt(0)
        m_kw = re.match(r"^\*\*关键词\*\*[：:]\s*(.*)$", kw_line)
        if m_kw:
            r_lbl = p_kw.add_run("关键词：")
            set_run_fonts(r_lbl, "宋体", "Times New Roman", 12.0, bold=True)
            r_val = p_kw.add_run(m_kw.group(1).strip())
            set_run_fonts(r_val, "宋体", "Times New Roman", 12.0, bold=True)
        else:
            add_rich_runs(p_kw, kw_line, size_pt=12.0, east_asia="宋体", base_bold=True)

    # Section 3: Table of Contents
    sec_toc = doc.add_section(WD_SECTION.NEW_PAGE)
    set_page_setup(sec_toc)
    clear_footer(sec_toc)

    p_th = doc.add_paragraph()
    p_th.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_th.paragraph_format.line_spacing = 1.5
    p_th.paragraph_format.space_before = Pt(18)
    p_th.paragraph_format.space_after = Pt(16)
    rth = p_th.add_run("目  录")
    set_run_fonts(rth, "华文中宋", "Times New Roman", 22.0, bold=True)
    add_toc_field(doc)

    # Section 4: Main Body + References + Appendix (restart page number at 1)
    sec_body = doc.add_section(WD_SECTION.NEW_PAGE)
    set_page_setup(sec_body)
    add_page_number_footer(sec_body, restart_at=1)

    in_refs = False
    in_code = False
    code_buf: list[str] = []
    last_table_caption = ""

    i = body_start_idx
    n = len(raw_lines)
    while i < n:
        ln = raw_lines[i]
        s = ln.strip()

        # Fenced code block
        if s.startswith("```"):
            if not in_code:
                in_code = True
                code_buf = []
            else:
                in_code = False
                add_code_block(doc, code_buf)
                code_buf = []
            i += 1
            continue
        if in_code:
            code_buf.append(ln)
            i += 1
            continue

        if not s or s == "---":
            i += 1
            continue

        # Headings
        if s.startswith("## "):
            h_text = s[3:].strip()
            in_refs = (h_text == "参考文献")
            page_break = h_text in ("参考文献", "附录")
            display_h = "附  录" if h_text == "附录" else h_text
            add_heading_1(doc, display_h, page_break_before=page_break)
            i += 1
            continue

        if s.startswith("### "):
            add_heading_2(doc, s[4:].strip())
            i += 1
            continue

        if s.startswith("#### "):
            add_heading_3(doc, s[5:].strip())
            i += 1
            continue

        # Image line: ![alt](path)
        m_img = re.match(r"^!\[[^\]]*\]\(([^)]+)\)$", s)
        if m_img:
            rel_path = m_img.group(1).strip()
            img_path = (PAPER_DIR / rel_path).resolve()
            if img_path.exists():
                p_img = doc.add_paragraph()
                p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_img.paragraph_format.space_before = Pt(8)
                p_img.paragraph_format.space_after = Pt(2)
                p_img.paragraph_format.keep_with_next = True
                p_img.add_run().add_picture(str(img_path), width=Cm(14.8))
            i += 1
            continue

        # Table caption: **表 ...**
        if re.match(r"^\*\*表\s+[A-Z0-9]+-\d+.*\*\*$", s):
            cap = s[2:-2].strip()
            last_table_caption = cap
            p_cap = doc.add_paragraph()
            p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_cap.paragraph_format.line_spacing = 1.25
            p_cap.paragraph_format.space_before = Pt(8)
            p_cap.paragraph_format.space_after = Pt(4)
            p_cap.paragraph_format.first_line_indent = Pt(0)
            p_cap.paragraph_format.keep_with_next = True
            add_rich_runs(p_cap, cap, size_pt=10.5, east_asia="黑体", base_bold=True)
            i += 1
            continue

        # Figure caption: **图 ...**
        if re.match(r"^\*\*图\s+\d+-\d+.*\*\*$", s):
            cap = s[2:-2].strip()
            # Peek next non-empty line to see if a figure note (> **图注**...) follows
            has_note = False
            j = i + 1
            while j < n and not raw_lines[j].strip():
                j += 1
            if j < n and raw_lines[j].strip().startswith("> "):
                has_note = True
            p_cap = doc.add_paragraph()
            p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_cap.paragraph_format.line_spacing = 1.25
            p_cap.paragraph_format.space_before = Pt(2)
            p_cap.paragraph_format.space_after = Pt(2 if has_note else 8)
            p_cap.paragraph_format.first_line_indent = Pt(0)
            p_cap.paragraph_format.keep_with_next = has_note
            add_rich_runs(p_cap, cap, size_pt=10.5, east_asia="黑体", base_bold=True)
            i += 1
            continue

        # Markdown table block
        if s.startswith("|") and s.endswith("|"):
            tbl_lines = []
            while i < n and raw_lines[i].strip().startswith("|") and raw_lines[i].strip().endswith("|"):
                tbl_lines.append(raw_lines[i].strip())
                i += 1
            add_markdown_table(doc, tbl_lines, last_table_caption)
            continue

        # Blockquote (Table notes or script path notes)
        if s.startswith("> "):
            note_txt = s[2:].strip()
            add_table_note(doc, note_txt)
            i += 1
            continue

        # References entry
        if in_refs and re.match(r"^\[\d+\]\s+", s):
            p_ref = doc.add_paragraph()
            p_ref.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p_ref.paragraph_format.line_spacing = 1.4
            p_ref.paragraph_format.space_before = Pt(0)
            p_ref.paragraph_format.space_after = Pt(2)
            p_ref.paragraph_format.left_indent = Pt(22)
            p_ref.paragraph_format.first_line_indent = Pt(-22)
            add_rich_runs(p_ref, s, size_pt=10.5, east_asia="宋体")
            i += 1
            continue

        # Normal body paragraph
        add_body_para(doc, s, first_indent_pt=24.0)
        i += 1

    doc.save(str(DOCX_PATH))
    print(f"[1/2] Saved formatted Word document -> {DOCX_PATH}")


def export_pdf_via_word():
    import win32com.client as win32

    word = win32.DispatchEx("Word.Application")
    word.Visible = False
    word.DisplayAlerts = 0
    try:
        doc = word.Documents.Open(str(DOCX_PATH.resolve()))
        # Update TOC and tighten TOC styles so the entire TOC fits on 1 page
        for toc in doc.TablesOfContents:
            toc.Update()
        for st_id, sp_b, sp_a, sz in [(-20, 2, 1, 11.5), (-21, 0, 1, 10.5)]:
            # wdStyleTOC1 = -20, wdStyleTOC2 = -21
            try:
                st = doc.Styles(st_id)
                st.Font.Size = sz
                st.ParagraphFormat.LineSpacingRule = 0  # single
                st.ParagraphFormat.SpaceBefore = sp_b
                st.ParagraphFormat.SpaceAfter = sp_a
            except Exception:
                pass
        for toc in doc.TablesOfContents:
            toc.Update()
        doc.Fields.Update()
        doc.Repaginate()
        doc.Save()
        # wdFormatPDF = 17
        doc.ExportAsFixedFormat(
            OutputFileName=str(PDF_PATH.resolve()),
            ExportFormat=17,
            OpenAfterExport=False,
            OptimizeFor=0,
            CreateBookmarks=1,
        )
        pages = doc.ComputeStatistics(2)  # wdStatisticPages = 2
        doc.Close(False)
        print(f"[2/2] Updated TOC & exported PDF ({pages} pages) -> {PDF_PATH}")
    finally:
        word.Quit()


if __name__ == "__main__":
    if "--pdf-only" not in sys.argv:
        parse_and_build()
    if "--docx-only" not in sys.argv:
        export_pdf_via_word()
