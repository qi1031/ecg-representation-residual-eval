# -*- coding: utf-8 -*-
"""比较官方 v1.0.3 headers 与本地 headers 的 #Dx/#Age/#Sex。"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
G = Path(__file__).resolve().parents[1] / "data" / "raw" / "georgia"
EXT = ROOT / "data/phase4_5A1_georgia_header_staging/extracted_headers"
CMP = ROOT / "data/phase4_5A1_georgia_header_staging/comparison"


def comments(p: Path) -> dict:
    d = {}
    for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
        if ln.startswith("#"):
            k, _, v = ln[1:].partition(":")
            d[k.strip()] = v.strip()
    return d


rows, dx_diff, age_diff, sex_diff = [], [], [], []
for hp in sorted(G.glob("*.hea")):
    rid = hp.stem
    n = int(rid[1:])
    g = n // 1000 + 1 if n < 10000 else 11
    op = EXT / f"g{g}" / f"{rid}.hea"
    a, b = comments(hp), comments(op)
    if a.get("Dx", "").replace(" ", "") != b.get("Dx", "").replace(" ", ""):
        dx_diff.append((rid, a.get("Dx"), b.get("Dx")))
    if a.get("Age") != b.get("Age"):
        age_diff.append((rid, a.get("Age"), b.get("Age")))
    if a.get("Sex") != b.get("Sex"):
        sex_diff.append((rid, a.get("Sex"), b.get("Sex")))
    rows.append({"record_id": rid, "dx_equal": a.get("Dx", "").replace(" ", "") == b.get("Dx", "").replace(" ", ""),
                 "age_equal": a.get("Age") == b.get("Age"),
                 "sex_equal": a.get("Sex") == b.get("Sex")})
summary = {"n": len(rows), "dx_mismatch": len(dx_diff), "age_mismatch": len(age_diff),
           "sex_mismatch": len(sex_diff), "dx_examples": dx_diff[:10],
           "age_examples": age_diff[:10], "sex_examples": sex_diff[:10]}
(CMP / "header_comments_comparison.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(summary, ensure_ascii=False, indent=2))
