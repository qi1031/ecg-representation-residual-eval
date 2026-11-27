# -*- coding: utf-8 -*-
from __future__ import annotations
import json
from pathlib import Path

G = Path(__file__).resolve().parents[1] / "data" / "raw" / "georgia"
E = Path(__file__).resolve().parents[1] / "data" / "phase4_5A1_georgia_header_staging" / "extracted_headers"


def cm(p):
    d = {}
    for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
        if ln.startswith("#"):
            a, _, b = ln[1:].partition(":")
            d[a.strip()] = b.strip()
    return d


dx_set_diff, age_diff, age_nan, examples = 0, 0, 0, []
for hp in G.glob("*.hea"):
    rid = hp.stem
    k = int(rid[1:])
    g = k // 1000 + 1 if k < 10000 else 11
    a, b = cm(hp), cm(E / f"g{g}" / f"{rid}.hea")
    sa = {x.strip() for x in a.get("Dx", "").split(",") if x.strip()}
    sb = {x.strip() for x in b.get("Dx", "").split(",") if x.strip()}
    if sa != sb:
        dx_set_diff += 1
        examples.append((rid, a.get("Dx"), b.get("Dx")))
    if a.get("Age") != b.get("Age"):
        age_diff += 1
        if str(b.get("Age")).lower() == "nan":
            age_nan += 1
print(json.dumps({"dx_set_diff": dx_set_diff, "age_diff": age_diff,
                  "official_age_nan": age_nan, "examples": examples[:5]},
                 ensure_ascii=False, indent=2))
