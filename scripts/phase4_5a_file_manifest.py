# -*- coding: utf-8 -*-
"""Phase 4.5A：Georgia 完整文件清单（10,344 对）。"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

G = Path(__file__).resolve().parents[1] / "data" / "raw" / "georgia"
R = Path(__file__).resolve().parents[1] / "reports"
sig = pd.read_csv(R / "phase4_5A_georgia_signal_records.csv", encoding="utf-8-sig")
rows = []
for hp in sorted(G.glob("*.hea")):
    rid = hp.stem
    mp = G / f"{rid}.mat"
    rows.append({"record_id": rid, "header": hp.name, "signal": mp.name,
                 "header_bytes": hp.stat().st_size,
                 "signal_bytes": mp.stat().st_size if mp.exists() else None,
                 "header_present": True, "signal_present": mp.exists()})
df = pd.DataFrame(rows).merge(
    sig[["record_id", "signal_sha1", "shape_ok", "dtype_ok", "checksum_ok_all"]],
    on="record_id", how="left")
df.to_csv(R / "phase4_5A_georgia_file_manifest.csv", index=False, encoding="utf-8-sig")
print("file manifest written", len(df))
