#!/usr/bin/env python3
"""Regenerate manuscript.docx from manuscript.md, then manuscript.pdf via LibreOffice.

Keeps the shipped docx/pdf in sync with the markdown source (the source of
truth). Handles the subset of Markdown used in this manuscript: headings,
bold/italic/inline code, links, blockquotes, numbered/bulleted lists,
pipe tables, and standalone images with captions.
Requires: python-docx, libreoffice (for the PDF step).
"""
import re
import subprocess
import sys
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt

ROOT = Path(__file__).resolve().parent
FONT = "Noto Serif CJK SC"
INLINE = re.compile(
    r"(\*\*.+?\*\*|\*[^*]+?\*|`[^`]+?`|\[[^\]]+?\]\([^)]+?\))"
)
IMAGE = re.compile(r"^!\[([^\]]*)\]\(([^)]+)\)\s*$")


def set_font(run, size=None, bold=None, italic=None, mono=False):
    run.font.name = "DejaVu Sans Mono" if mono else FONT
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.get_or_add_rFonts()
    rfonts.set(qn("w:eastAsia"), FONT)
    if size:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic


def add_inline(par, text, size=10.5):
    for tok in INLINE.split(text):
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**"):
            set_font(par.add_run(tok[2:-2]), size, bold=True)
        elif tok.startswith("*") and tok.endswith("*") and len(tok) > 2:
            set_font(par.add_run(tok[1:-1]), size, italic=True)
        elif tok.startswith("`") and tok.endswith("`"):
            set_font(par.add_run(tok[1:-1]), size - 0.5, mono=True)
        elif tok.startswith("[") and re.match(r"\[[^\]]+\]\([^)]+\)$", tok):
            m = re.match(r"\[([^\]]+)\]\(([^)]+)\)", tok)
            label, url = m.group(1), m.group(2)
            set_font(par.add_run(label), size)
            if url.startswith("http"):
                set_font(par.add_run(f" ({url})"), size - 1)
        else:
            set_font(par.add_run(tok), size)


def split_row(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def build(md_path, docx_path):
    lines = md_path.read_text(encoding="utf-8").splitlines()
    doc = Document()
    for section in doc.sections:
        section.top_margin = section.bottom_margin = Cm(2.2)
        section.left_margin = section.right_margin = Cm(2.2)
    normal = doc.styles["Normal"]
    normal.font.name = FONT
    normal.font.size = Pt(10.5)
    normal.paragraph_format.space_after = Pt(4)
    normal.paragraph_format.line_spacing = 1.15

    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        i += 1
        if not line.strip() or line.strip().startswith("<!--") or line.strip() == "---":
            continue
        if line.startswith("|"):  # pipe table
            rows = [split_row(line)]
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                rows.append(split_row(lines[i]))
                i += 1
            rows = [r for r in rows if not all(set(c) <= set("-: ") for c in r)]
            table = doc.add_table(rows=len(rows), cols=len(rows[0]))
            table.style = "Table Grid"
            for r, row in enumerate(rows):
                for c, cell in enumerate(row):
                    par = table.cell(r, c).paragraphs[0]
                    add_inline(par, cell, size=9)
                    if r == 0:
                        for run in par.runs:
                            run.bold = True
            doc.add_paragraph()
            continue
        m = IMAGE.match(line.strip())
        if m:
            caption, rel = m.group(1), m.group(2)
            par = doc.add_paragraph()
            par.alignment = WD_ALIGN_PARAGRAPH.CENTER
            par.add_run().add_picture(str(ROOT / rel), width=Inches(6.0))
            cap = doc.add_paragraph()
            cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            set_font(cap.add_run(caption), 9, italic=True)
            continue
        m = re.match(r"^(#{1,4})\s+(.*)$", line)
        if m:
            level = len(m.group(1))
            par = doc.add_paragraph()
            par.paragraph_format.space_before = Pt(14 if level <= 2 else 10)
            par.paragraph_format.space_after = Pt(4)
            if level == 1:
                par.alignment = WD_ALIGN_PARAGRAPH.CENTER
            add_inline(par, m.group(2), size={1: 16, 2: 13, 3: 11.5, 4: 10.5}[level])
            for run in par.runs:
                run.bold = True
            continue
        if line.lstrip().startswith(">"):
            par = doc.add_paragraph()
            par.paragraph_format.left_indent = Cm(0.6)
            add_inline(par, line.lstrip()[1:].strip())
            for run in par.runs:
                run.italic = True
            continue
        m = re.match(r"^\s*(?:[-*]|\d+\.)\s+(.*)$", line)
        if m:
            par = doc.add_paragraph(style="List Bullet")
            add_inline(par, m.group(1))
            continue
        # plain paragraph: merge wrapped continuation lines
        text = line.strip()
        while i < len(lines) and lines[i].strip() and not re.match(
            r"^(#{1,4}\s|\||>|!\[|\s*(?:[-*]|\d+\.)\s)", lines[i]
        ):
            text += " " + lines[i].strip()
            i += 1
        par = doc.add_paragraph()
        if text.startswith("**") and text.endswith("**") and len(text) < 80:
            par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_inline(par, text)
    doc.save(docx_path)


def main():
    md, docx = ROOT / "manuscript.md", ROOT / "manuscript.docx"
    build(md, docx)
    print(f"wrote {docx} ({docx.stat().st_size} bytes)")
    r = subprocess.run(
        ["libreoffice", "--headless", "--convert-to", "pdf",
         "--outdir", str(ROOT), str(docx)],
        capture_output=True, text=True, timeout=300,
    )
    pdf = ROOT / "manuscript.pdf"
    if r.returncode != 0 or not pdf.exists():
        print(r.stdout, r.stderr, file=sys.stderr)
        sys.exit("PDF conversion failed")
    print(f"wrote {pdf} ({pdf.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
