# -*- coding: utf-8 -*-
"""补齐 header 对照表中的 local adc_zero 字段（只读原始 header）。"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
G = Path(__file__).resolve().parents[1] / "data" / "raw" / "georgia"
p = ROOT / "reports/phase4_5A1_header_comparison.csv"
df = pd.read_csv(p, encoding="utf-8-sig")
vals = {}
for rid, g in df.groupby("record_id"):
    lines = [ln for ln in (G / f"{rid}.hea").read_text(encoding="utf-8", errors="replace").splitlines()
             if ln and not ln.startswith("#")]
    for i, ln in enumerate(lines[1:]):
        vals[(rid, i + 1)] = int(ln.split()[4])
df["adc_zero_local"] = [vals.get((r, l)) for r, l in zip(df.record_id, df.lead_index)]
df.to_csv(p, index=False, encoding="utf-8-sig")
print("adc_zero patched", df.adc_zero_local.notna().sum(), len(df))
