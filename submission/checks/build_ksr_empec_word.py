#!/usr/bin/env python3
"""Build the Word files for the KSR article and its supplement with pandoc.

Layout for submission to Empirical Economics (Springer; Word accepted; figures in the body):
Times New Roman 12 point, double spacing, one-inch margins, page numbers,
references with a hanging indent, tables single spaced at 10 point, each figure
with its caption after the paragraph that first cites it. Run from anywhere:
    python3 submission/checks/build_ksr_empec_word.py
Writes submission/KSR_manuscript_EmpEc.docx and submission/KSR_EmpEc_OnlineResource1.docx.
Needs pandoc and python-docx.
"""
import os, re, subprocess, tempfile
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

SUB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(SUB, "figures_ksr_empec")
FONT = "Times New Roman"


def set_font(style, size, bold=None, italic=None):
    f = style.font
    f.name, f.size, f.color.rgb = FONT, Pt(size), RGBColor(0, 0, 0)
    if bold is not None:
        f.bold = bold
    if italic is not None:
        f.italic = italic
    rpr = style.element.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts")
        rpr.append(rf)
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rf.set(qn(a), FONT)
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
        if rf.get(qn(a)) is not None:
            del rf.attrib[qn(a)]


def reference_doc(path):
    subprocess.run("pandoc -o %s --print-default-data-file reference.docx" % path, shell=True, check=True)
    d = Document(path)
    names = {s.name: s for s in d.styles}
    for n in ("Normal", "Body Text", "First Paragraph"):
        if n in names:
            st = names[n]
            set_font(st, 12)
            pf = st.paragraph_format
            pf.line_spacing, pf.space_before, pf.space_after = 2.0, Pt(0), Pt(0)
            if n == "Body Text":
                pf.first_line_indent = Inches(0.5)
    for n in ("Compact", "Table Caption", "Image Caption", "Captioned Figure"):
        if n in names:
            st = names[n]
            set_font(st, 10)
            pf = st.paragraph_format
            pf.line_spacing, pf.space_before, pf.space_after = 1.0, Pt(2), Pt(2)
            pf.first_line_indent = Inches(0)
    for n, size, bold, italic in (("Title", 14, True, False), ("Heading 1", 12, True, False),
                                   ("Heading 2", 12, True, False), ("Heading 3", 12, True, True),
                                   ("Author", 12, False, False), ("Abstract", 12, False, False)):
        if n in names:
            st = names[n]
            set_font(st, size, bold, italic)
            pf = st.paragraph_format
            pf.line_spacing, pf.space_before, pf.space_after = 2.0, Pt(12 if n.startswith("Heading") else 0), Pt(0)
            pf.keep_with_next = True
    names["Title"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    ref = d.styles.add_style("Reference", 1)
    ref.base_style = names["Normal"]
    set_font(ref, 12)
    pf = ref.paragraph_format
    pf.line_spacing, pf.left_indent, pf.first_line_indent = 2.0, Inches(0.5), Inches(-0.5)
    for sec in d.sections:
        sec.left_margin = sec.right_margin = sec.top_margin = sec.bottom_margin = Inches(1)
        p = sec.footer.paragraphs[0] if sec.footer.paragraphs else sec.footer.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run()
        for tag, text in (("begin", None), (None, "PAGE"), ("end", None)):
            if tag:
                e = OxmlElement("w:fldChar")
                e.set(qn("w:fldCharType"), tag)
            else:
                e = OxmlElement("w:instrText")
                e.set(qn("xml:space"), "preserve")
                e.text = text
            r._r.append(e)
        r.font.name, r.font.size = FONT, Pt(12)
    d.save(path)


def build(md, docx, figures, refdoc):
    s = open(os.path.join(SUB, md), encoding="utf-8").read().replace("\r\n", "\n")
    n = 0
    if figures:
        a, b = s.index("\n## References\n"), s.index("\n## Figure Captions\n")
        caps = dict(re.findall(r"^\*\*Fig\. (\d+)\*\*(.*)$", s[b:], flags=re.M))
        assert sorted(caps) == [str(i) for i in range(1, 7)], sorted(caps)
        body = s[a + len("\n## References\n"):b].strip("\n")
        main = s[:a]
        paras = main.split("\n\n")
        placed = set()
        for i, p in enumerate(paras):
            for k in re.findall(r"Fig\. (\d+)", p):
                if k in caps and k not in placed and not p.startswith(("|", "**Table", "#")):
                    png = os.path.join(FIG, "Fig%s.png" % k)
                    assert os.path.exists(png), png
                    paras[i] = paras[i] + "\n\n![](%s){width=6in}\n\n**Fig. %s**%s" % (png, k, caps[k])
                    placed.add(k)
        n = len(placed)
        assert n == 6, "placed %d of 6 figures" % n
        s = "\n\n".join(paras) + "\n## References\n\n::: {custom-style=\"Reference\"}\n" + body + "\n:::\n"
    with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False, encoding="utf-8") as f:
        f.write(s)
    out = os.path.join(SUB, docx)
    subprocess.run(["pandoc", f.name, "-f", "markdown", "--reference-doc", refdoc, "-o", out], check=True)
    os.unlink(f.name)
    # tables: full width is pandoc's default; keep header rows repeating
    d = Document(out)
    # title block centred; captions, notes, keywords and displayed equations not indented
    front, heads = True, 0
    for par in d.paragraphs:
        t = par.text.strip()
        if par.style.name.startswith("Heading"):
            heads += 1
            if heads == 2:  # the title is the first heading; the block ends at the second
                front = False
        if front:
            par.alignment = WD_ALIGN_PARAGRAPH.CENTER
            par.paragraph_format.first_line_indent = Inches(0)
        elif re.match(r"(Table S?\d+\.?|Fig\. \d+|Notes?\.|Source\.|Keywords|JEL)", t) or par._p.findall(".//" + qn("m:oMath")):
            par.paragraph_format.first_line_indent = Inches(0)
    for t in d.tables:
        trpr = t.rows[0]._tr.get_or_add_trPr()
        e = OxmlElement("w:tblHeader")
        e.set(qn("w:val"), "true")
        trpr.append(e)
    d.save(out)
    print("wrote %s (%d figures, %d tables)" % (docx, n, len(d.tables)))


refdoc = os.path.join(tempfile.mkdtemp(), "reference.docx")
reference_doc(refdoc)
build("KSR_manuscript_EmpEc.md", "KSR_manuscript_EmpEc.docx", True, refdoc)
build("KSR_EmpEc_OnlineResource1.md", "KSR_EmpEc_OnlineResource1.docx", False, refdoc)
