"""python-docx helpers for an APA 7 student paper: A4, 12 pt, 1.5 line spacing.

Inline markup in body strings: <i>italic</i> and <b>bold</b>.
APA tables: bold "Table N", italic title, horizontal rules only (top, under the header, bottom).
"""
from __future__ import annotations

import re

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor

FONT = "Times New Roman"
BODY_PT = 12
TABLE_PT = 11
TEXT_WIDTH_CM = 21.0 - 2 * 2.54
_TAG = re.compile(r"(<i>.*?</i>|<b>.*?</b>|<sup>.*?</sup>)")


def new_document() -> Document:
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, side, Cm(2.54))
    st = doc.styles["Normal"]
    st.font.name, st.font.size = FONT, Pt(BODY_PT)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    pf = st.paragraph_format
    pf.line_spacing, pf.space_before, pf.space_after = 1.5, Pt(0), Pt(0)
    for name, align, italic, before in (("Heading 1", WD_ALIGN_PARAGRAPH.CENTER, False, 12),
                                        ("Heading 2", WD_ALIGN_PARAGRAPH.LEFT, False, 6),
                                        ("Heading 3", WD_ALIGN_PARAGRAPH.LEFT, True, 6)):
        h = doc.styles[name]
        h.font.name, h.font.size, h.font.bold, h.font.italic = FONT, Pt(BODY_PT), True, italic
        h.font.color.rgb = RGBColor(0, 0, 0)
        rpr = h.element.get_or_add_rPr()
        rf = rpr.find(qn("w:rFonts"))
        if rf is None:
            rf = OxmlElement("w:rFonts"); rpr.append(rf)
        for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
            rf.set(qn(a), FONT)
        for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
            if rf.get(qn(a)) is not None:
                del rf.attrib[qn(a)]
        hp = h.paragraph_format
        hp.alignment, hp.space_before, hp.space_after = align, Pt(before), Pt(0)
        hp.line_spacing, hp.keep_with_next, hp.first_line_indent = 1.5, True, Cm(0)
    return doc


def add_runs(p, text, size=None, italic=False, bold=False):
    runs = []
    for part in _TAG.split(text):
        if not part:
            continue
        it, bd = italic, bold
        if part.startswith("<i>"):
            part, it = part[3:-4], True
        elif part.startswith("<b>"):
            part, bd = part[3:-4], True
        sup = part.startswith("<sup>")
        if sup:
            part = part[5:-6]
        r = p.add_run(part)
        if sup:
            r.font.superscript = True
        r.italic, r.bold = it or None, bd or None
        if size:
            r.font.size = Pt(size)
        runs.append(r)
    return runs


def para(doc, text, indent=True, align=None, size=None, keep_next=False, italic=False, bold=False,
         spacing=None, space_after=0):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.first_line_indent = Cm(1.27) if indent else Cm(0)
    if align is not None:
        pf.alignment = align
    if spacing is not None:
        pf.line_spacing = spacing
    pf.space_after = Pt(space_after)
    pf.keep_with_next = keep_next or None
    add_runs(p, text, size=size, italic=italic, bold=bold)
    return p


def bullets(doc, items, numbered=False):
    out = []
    for k, t in enumerate(items, 1):
        p = doc.add_paragraph()
        pf = p.paragraph_format
        pf.left_indent, pf.first_line_indent = Cm(0.9), Cm(-0.6)
        pf.tab_stops.add_tab_stop(Cm(0.9))
        add_runs(p, (f"{k}.\t" if numbered else "•\t") + t)
        out.append(p)
    return out


def heading(doc, text, level, registry):
    p = doc.add_heading(text, level=level)
    registry.append((level, text))
    return p


def page_break(doc):
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


def _border(el, tag, edges):
    b = el.find(qn(tag))
    if b is None:
        b = OxmlElement(tag)
        after = {"w:tblBorders": ("shd", "tblLayout", "tblCellMar", "tblLook", "tblCaption", "tblDescription"),
                 "w:tcBorders": ("shd", "noWrap", "tcMar", "textDirection", "tcFitText", "vAlign", "hideMark")}[tag]
        nxt = next((c for c in el if c.tag.split("}")[-1] in after), None)
        el.append(b) if nxt is None else nxt.addprevious(b)
    for edge, val in edges.items():
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), val)
        if val != "nil":
            e.set(qn("w:sz"), "8"); e.set(qn("w:space"), "0"); e.set(qn("w:color"), "000000")
        b.append(e)


def caption(doc, label, title):
    p = para(doc, f"<b>{label}</b>", indent=False, keep_next=True)
    p.paragraph_format.space_before = Pt(6)
    para(doc, "<i>" + title.replace("<i>", "").replace("</i>", "") + "</i>", indent=False, keep_next=True)


def note(doc, text):
    p = para(doc, "<i>Note.</i> " + text, indent=False, size=TABLE_PT, spacing=1.0, space_after=8)
    return p


def apa_table(doc, label, title, header, rows, widths_cm, note_text=None, align=None, size=TABLE_PT):
    """APA 7 table: bold number, italic title, horizontal rules only."""
    caption(doc, label, title)
    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    tblPr = t._tbl.tblPr
    _border(tblPr, "w:tblBorders", {"top": "single", "start": "nil", "bottom": "single", "end": "nil",
                                     "insideH": "nil", "insideV": "nil"})
    align = align or (["left"] + ["center"] * (len(header) - 1))
    for r, values in enumerate([header] + rows):
        tr = t.rows[r]
        trPr = tr._tr.get_or_add_trPr()
        cs = OxmlElement("w:cantSplit"); trPr.append(cs)
        if r == 0:
            th = OxmlElement("w:tblHeader"); trPr.append(th)
        for c, v in enumerate(values):
            cell = tr.cells[c]
            cell.width = Cm(widths_cm[c])
            p = cell.paragraphs[0]
            p.paragraph_format.line_spacing = 1.0
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.space_before = Pt(1.5)
            p.paragraph_format.space_after = Pt(1.5)
            p.paragraph_format.alignment = {"left": WD_ALIGN_PARAGRAPH.LEFT, "center": WD_ALIGN_PARAGRAPH.CENTER,
                                            "right": WD_ALIGN_PARAGRAPH.RIGHT}[align[c]]
            if r == 0 or (len(rows) <= 8 and r < len(rows)):
                p.paragraph_format.keep_with_next = True
            add_runs(p, str(v), size=size)
            if r == 0:
                tcPr = cell._tc.get_or_add_tcPr()
                _border(tcPr, "w:tcBorders", {"bottom": "single"})
    for c, w in enumerate(widths_cm):
        t.columns[c].width = Cm(w)
    if note_text:
        note(doc, note_text)
    else:
        doc.add_paragraph().paragraph_format.line_spacing = 1.0
    return t


def figure(doc, label, title, path, width_cm=15.0, note_text=None):
    caption(doc, label, title)
    p = doc.add_paragraph()
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.keep_with_next = bool(note_text) or None
    p.add_run().add_picture(str(path), width=Cm(width_cm))
    if note_text:
        note(doc, note_text)


def _fld(run, kind, text=None):
    el = OxmlElement("w:fldChar" if kind != "instr" else "w:instrText")
    if kind == "instr":
        el.set(qn("xml:space"), "preserve"); el.text = text
    else:
        el.set(qn("w:fldCharType"), kind)
    run._r.append(el)


def page_number_header(doc):
    for sec in doc.sections:
        hp = sec.header.paragraphs[0]
        hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        r = hp.add_run(); _fld(r, "begin")
        r = hp.add_run(); _fld(r, "instr", " PAGE ")
        r = hp.add_run(); _fld(r, "separate")
        r = hp.add_run("1")
        r = hp.add_run(); _fld(r, "end")
        for r in hp.runs:
            r.font.name, r.font.size = FONT, Pt(BODY_PT)


def toc(doc, entries, pages):
    """A real Word TOC field whose cached result is filled with the rendered page numbers.

    Word shows the cached entries and refreshes them on F9 or when asked on opening."""
    tab_pos = Cm(TEXT_WIDTH_CM)
    paras = []
    for k, (level, text) in enumerate(entries):
        p = doc.add_paragraph()
        pf = p.paragraph_format
        pf.first_line_indent, pf.left_indent = Cm(0), Cm(0.8 * (level - 1))
        pf.tab_stops.add_tab_stop(tab_pos, WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
        if k == 0:
            r = p.add_run(); _fld(r, "begin")
            r = p.add_run(); _fld(r, "instr", ' TOC \\o "1-2" \\h \\z \\u ')
            r = p.add_run(); _fld(r, "separate")
        p.add_run(f"{text}\t{pages.get(text, '')}")
        paras.append(p)
    r = paras[-1].add_run(); _fld(r, "end")
    settings = doc.settings.element
    uf = OxmlElement("w:updateFields"); uf.set(qn("w:val"), "true")
    later = {"hdrShapeDefaults", "footnotePr", "endnotePr", "compat", "docVars", "rsids", "mathPr",
             "attachedSchema", "themeFontLang", "clrSchemeMapping", "doNotIncludeSubdocsInStats",
             "doNotAutoCompressPictures", "forceUpgrade", "captions", "readModeInkLockDown", "smartTagType",
             "schemaLibrary", "shapeDefaults", "doNotEmbedSmartTags", "decimalSymbol", "listSeparator"}
    nxt = next((c for c in settings if c.tag.split("}")[-1] in later), None)
    if nxt is None:
        settings.append(uf)
    else:
        nxt.addprevious(uf)
    zoom = settings.find(qn("w:zoom"))
    if zoom is not None and zoom.get(qn("w:percent")) is None:
        zoom.set(qn("w:percent"), "100")


def reference(doc, text):
    p = para(doc, text, indent=False)
    p.paragraph_format.left_indent = Cm(1.27)
    p.paragraph_format.first_line_indent = Cm(-1.27)
    return p


def mono(doc, text, size=9):
    for line in text.rstrip("\n").split("\n"):
        p = doc.add_paragraph()
        p.paragraph_format.line_spacing = 1.0
        p.paragraph_format.first_line_indent = Cm(0)
        r = p.add_run(line if line else " ")
        r.font.name, r.font.size = "Courier New", Pt(size)
        r._r.get_or_add_rPr().get_or_add_rFonts().set(qn("w:hAnsi"), "Courier New")


def comment(doc, runs, text):
    doc.add_comment(runs, text=text, author="Draft check", initials="DC")
