# -*- coding: utf-8 -*-
"""检查 PDF 完整性：章节、图表引用、参考文献、异常字符。"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pymupdf

sys.stdout.reconfigure(encoding="utf-8")
pdf = Path(__file__).resolve().parents[1] / "paper" / "phase4" / "main.pdf"
d = pymupdf.open(pdf)
txt = "\n".join(p.get_text() for p in d)
words = len(re.findall(r"[A-Za-z][A-Za-z'-]+", txt))
print("pages", d.page_count, "words", words)
for h in ["Introduction", "Materials and Methods", "Results", "Discussion",
          "Limitations", "Conclusion", "References"]:
    print(f"{h}: {'YES' if h in txt else 'NO'}")
print("Figure refs:", len(re.findall(r"Figure \d", txt)),
      "Table refs:", len(re.findall(r"Table \d", txt)))
print("inverted punctuation:", txt.count("¡"), txt.count("¿"))
print("unresolved ??:", txt.count("??"))
bbl = (pdf.parent / "main.bbl").read_text(encoding="utf-8", errors="replace")
print("bibitems:", bbl.count(r"\bibitem"))
