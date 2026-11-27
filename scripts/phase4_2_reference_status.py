# -*- coding: utf-8 -*-
"""Phase 4.2 任务1：生成唯一权威的参考文献状态表，并检查 bib 注记一致性。

分类规则（明示，避免口径漂移）：
- authors_status: full = 完整作者列表或数据/方法文献的标准 et al. 缩写；
  partial = 仅第一作者或前几位（用户提供的论文）；placeholder = 合成占位标签。
- overall: complete = full 作者 + 题名 + 期刊年份 + 卷期页 + DOI 均确认；
  usable_partial_authors = partial 作者但其余字段完整；
  needs_verification = 作者占位，或 DOI/卷期页缺失。
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "reports"
BIB = ROOT / "paper" / "phase4" / "references.bib"

# key, title, venue_year, vol_pages, doi, authors, overall, missing, suggested_source
rows = [
    ("sun2022dynamic", "complete", "complete", "complete", "complete", "partial",
     "usable_partial_authors", "full author list", "publisher page / Crossref"),
    ("sun2025multilead", "complete", "complete", "complete", "complete", "partial",
     "usable_partial_authors", "full author list", "publisher page / Crossref"),
    ("qu2024shapelets", "complete", "complete", "complete", "complete", "partial",
     "usable_partial_authors", "full author list", "publisher page / Crossref"),
    ("wang2023cdg", "complete", "complete", "complete", "complete", "partial",
     "usable_partial_authors", "full author list", "publisher page / Crossref"),
    ("agstdf2026", "complete", "complete", "missing", "complete", "placeholder",
     "needs_verification", "author list; final volume/pages", "IEEE Xplore early-access page"),
    ("liang2024ensemble", "complete", "complete", "complete", "missing", "partial",
     "needs_verification", "author list; DOI", "IOP publisher page / Crossref"),
    ("concurrent2024", "complete", "complete", "complete", "missing", "placeholder",
     "needs_verification", "author list; DOI", "IEEE Xplore (article 2527914)"),
    ("radiation2024", "complete", "complete", "complete", "complete", "placeholder",
     "needs_verification", "author list", "Springer page / Crossref"),
    ("earlymi2022", "complete", "complete", "complete", "missing", "placeholder",
     "needs_verification", "author list; DOI", "Elsevier / Crossref"),
    ("multiphase2024", "complete", "complete", "complete", "missing", "placeholder",
     "needs_verification", "author list; DOI", "Elsevier / Crossref"),
    ("jrqa2024", "complete", "complete", "missing", "missing", "placeholder",
     "needs_verification", "author list; pages; DOI", "IEEE Xplore (vol. 73)"),
    ("liu2022acs", "partial", "complete", "complete", "missing", "partial",
     "needs_verification", "official English title; DOI", "CNKI / Wanfang record"),
    ("sun2020cdg", "partial", "complete", "missing", "missing", "partial",
     "needs_verification", "volume/pages; DOI", "CNKI / Wanfang record"),
    ("wagner2020ptbxl", "complete", "complete", "complete", "complete", "full",
     "complete", "", "—"),
    ("goldberger2000physionet", "complete", "complete", "complete", "complete", "full",
     "complete", "", "—"),
    ("he2016resnet", "complete", "complete", "complete", "n/a", "full",
     "complete", "", "—"),
    ("bai2018tcn", "complete", "complete", "n/a", "n/a", "full",
     "complete", "", "—"),
    ("hannun2019cardiologist", "complete", "complete", "complete", "complete", "full",
     "complete", "", "—"),
    ("strodthoff2021benchmarks", "complete", "complete", "unverified", "unverified", "partial",
     "needs_verification", "author list confirmation; volume/pages; DOI", "IEEE Xplore / Crossref"),
]

out = R / "phase4_2_reference_status.csv"
with out.open("w", newline="", encoding="utf-8-sig") as fh:
    w = csv.writer(fh)
    w.writerow(["key", "title_status", "venue_year_status", "vol_pages_status",
                "doi_status", "authors_status", "overall_status", "missing_fields",
                "suggested_source"])
    w.writerows(rows)

counts = {}
for r in rows:
    counts[r[6]] = counts.get(r[6], 0) + 1
print("counts:", counts)
print("needs_verification placeholder authors:",
      sum(1 for r in rows if r[6] == "needs_verification" and r[5] == "placeholder"))

# bib 注记检查
bib = BIB.read_text(encoding="utf-8")
need = [r[0] for r in rows if r[6] == "needs_verification"]
missing_note = []
for key in need:
    i = bib.find("@" + "article{" + key) if "@article{" + key in bib else bib.find("{ " + key)
    if i == -1:
        i = bib.find(key)
    j = bib.find("@", i + 1)
    block = bib[i:j if j != -1 else len(bib)]
    if "Metadata to be verified" not in block:
        missing_note.append(key)
print("needs_verification entries:", need)
print("without 'Metadata to be verified':", missing_note)
