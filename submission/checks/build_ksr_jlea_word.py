#!/usr/bin/env python3
"""Build the Word files for the KSR article and its supplement with pandoc.

Each figure is placed under its caption in the Figure Captions section. Run from anywhere:
    python3 submission/checks/build_ksr_jlea_word.py
Writes submission/KSR_manuscript_JLEA.docx and submission/KSR_JLEA_Supplement.docx.
"""
import os, re, subprocess, sys, tempfile
SUB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(SUB, "figures_ksr_jlea")

def build(md, docx, figures):
    s = open(os.path.join(SUB, md), encoding="utf-8").read().replace("\r\n", "\n")
    n = 0
    if figures:
        def add(m):
            png = os.path.join(FIG, "Figure_%s.png" % m.group(1))
            assert os.path.exists(png), png
            return m.group(0) + "\n\n![](%s){width=6in}\n" % png
        s, n = re.subn(r"^\*\*Figure (\d+)\.\*\*.*$", add, s, flags=re.M)
        assert n == 6, "expected 6 figure captions, found %d" % n
    with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False, encoding="utf-8") as f:
        f.write(s)
    subprocess.run(["pandoc", f.name, "-f", "markdown", "-o", os.path.join(SUB, docx)], check=True)
    os.unlink(f.name)
    print("wrote %s (%d figures)" % (docx, n))

build("KSR_manuscript_JLEA.md", "KSR_manuscript_JLEA.docx", True)
build("KSR_JLEA_Supplement.md", "KSR_JLEA_Supplement.docx", False)
