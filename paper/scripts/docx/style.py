"""Give the pandoc .docx an IEEE-like look: Times New Roman, 10 pt body, centered title and authors,
bordered tables in 8 pt, figures sized to the page."""
import sys, docx
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

src, out = sys.argv[1:3]
d = docx.Document(src)
sec = d.sections[0]
sec.page_width, sec.page_height = Inches(8.5), Inches(11)
for side in ("left_margin", "right_margin"): setattr(sec, side, Inches(0.9))
sec.top_margin, sec.bottom_margin = Inches(0.8), Inches(0.9)

BLACK = RGBColor(0, 0, 0)
def font(style, size, bold=None, italic=None, color=True):
    f = style.font
    f.name = "Times New Roman"; f.size = Pt(size)
    rpr = style.element.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None: rf = OxmlElement("w:rFonts"); rpr.append(rf)
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"): rf.set(qn(a), "Times New Roman")
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
        if rf.get(qn(a)) is not None: del rf.attrib[qn(a)]
    if bold is not None: f.bold = bold
    if italic is not None: f.italic = italic
    if color: f.color.rgb = BLACK

class _S:
    def __init__(self, styles): self.m = {st.name.lower(): st for st in styles}
    def __getitem__(self, k): return self.m[k.lower()]
    def __iter__(self): return iter(self.m.values())
S = _S(d.styles)
for name in ("Normal", "Body Text", "First Paragraph", "Compact", "Bibliography", "Block Text"):
    if name.lower() in S.m:
        font(S[name], 10)
        pf = S[name].paragraph_format
        pf.space_before, pf.space_after, pf.line_spacing = Pt(0), Pt(4), 1.0
for name in ("Body Text", "First Paragraph"):
    S[name].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
font(S["Title"], 22, bold=False)
S["Title"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
font(S["Author"], 10); S["Author"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
font(S["Abstract Title"], 9, bold=True, italic=True)
font(S["Abstract"], 9, bold=True)
S["Abstract"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
font(S["Heading 1"], 10, bold=False)
S["Heading 1"].font.small_caps = True
S["Heading 1"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
S["Heading 1"].paragraph_format.space_before, S["Heading 1"].paragraph_format.space_after = Pt(10), Pt(5)
font(S["Heading 2"], 10, bold=False, italic=True)
S["Heading 2"].paragraph_format.space_before, S["Heading 2"].paragraph_format.space_after = Pt(6), Pt(3)
for name in ("Caption", "Image Caption", "Table Caption"):
    font(S[name], 8, italic=False)
    S[name].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER if name == "Table Caption" else WD_ALIGN_PARAGRAPH.JUSTIFY
for name in ("Captioned Figure", "Figure"):
    S[name].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
font(S["Bibliography"], 8)

# figures: full text width, except the single-column budget plot (order as in main.tex)
widths = [6.7, 3.6, 6.0]  # architecture, budget sweep, reliability
for shp, w in zip(d.inline_shapes, widths):
    ratio = shp.height / shp.width
    shp.width = Inches(w); shp.height = int(Inches(w) * ratio)

# tables: top/bottom rules, header rule, 8 pt text, centered
def border(el, tag, sz="8"):
    b = OxmlElement(f"w:{tag}")
    for k, v in (("w:val", "single"), ("w:sz", sz), ("w:space", "0"), ("w:color", "000000")): b.set(qn(k), v)
    return b
for t in d.tables:
    t.alignment = 1
    tblPr = t._tbl.tblPr
    wide = len(t.columns) >= 8
    for el in list(tblPr):
        if el.tag in (qn("w:tblW"), qn("w:tblLayout")): tblPr.remove(el)
    tw = OxmlElement("w:tblW"); tw.set(qn("w:type"), "pct" if wide else "auto"); tw.set(qn("w:w"), "5000" if wide else "0"); tblPr.append(tw)
    lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "fixed" if wide else "autofit"); tblPr.append(lay)
    for tcW in list(t._tbl.iter(qn("w:tcW"))): tcW.getparent().remove(tcW)
    grid = t._tbl.find(qn("w:tblGrid"))
    if wide:  # MedQA results table: explicit column widths (inches) so the CIs fit on one line
        ws = [0.35, 1.3, 1.05, 0.45, 0.45, 0.38, 1.05, 0.45, 0.45, 0.38]
        for gc, w in zip(grid, ws): gc.set(qn("w:w"), str(int(w * 1440)))
    elif grid is not None:
        for gc in grid: gc.attrib.pop(qn("w:w"), None)
    old = tblPr.find(qn("w:tblBorders"))
    if old is not None: tblPr.remove(old)
    bs = OxmlElement("w:tblBorders"); bs.append(border(bs, "top", "10")); bs.append(border(bs, "bottom", "10"))
    tblPr.append(bs)
    for i, row in enumerate(t.rows):
        for cell in row.cells:
            if i == 0:
                tcPr = cell._tc.get_or_add_tcPr(); tb = OxmlElement("w:tcBorders"); tb.append(border(tb, "bottom", "6")); tcPr.append(tb)
            for p in cell.paragraphs:
                p.paragraph_format.space_after = Pt(0)
                for r in p.runs:
                    r.font.size = Pt(7.5 if wide else 8); r.font.name = "Times New Roman"
# small table notes that follow tables
for p in d.paragraphs:
    if p.text.startswith(("Pair C: 16 tokens", "Pair C models answer directly", "Pair B strict gaps", "aQwen3-4B", "C4: without evidence", "Accuracy uses the majority")):
        for r in p.runs: r.font.size = Pt(8)
d.save(out)
