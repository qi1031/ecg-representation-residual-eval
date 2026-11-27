# -*- coding: utf-8 -*-
"""Phase 4.5A：随机记录抽样核对 + Rx/Hx/Sx 与年龄统计。"""
from __future__ import annotations

import collections
import json
import random
from pathlib import Path

import pandas as pd

G = Path(__file__).resolve().parents[1] / "data" / "raw" / "georgia"
R = Path(__file__).resolve().parents[1] / "reports"
rec = pd.read_csv(R / "phase4_5A_georgia_record_codes.csv", encoding="utf-8-sig")

meta = {}
for rid in rec.record_id:
    lines = (G / f"{rid}.hea").read_text(encoding="latin-1").splitlines()
    d = {}
    for ln in lines:
        if ln.startswith("#"):
            k, _, v = ln[1:].partition(":")
            d[k.strip()] = v.strip()
    meta[rid] = d

random.seed(20251019)
multi = rec[rec.n_codes >= 3].record_id.tolist()
dup = rec[rec.n_raw > rec.n_codes].record_id.tolist()
sample_ids = random.sample(multi, 8) + random.sample(dup, 4)
rows = []
for rid in sample_ids:
    d = meta[rid]
    rows.append({"record_id": rid, "raw_Dx": d.get("Dx"), "parsed_dedup": rec.set_index("record_id").loc[rid, "codes"],
                 "n_raw": rec.set_index("record_id").loc[rid, "n_raw"],
                 "n_dedup": rec.set_index("record_id").loc[rid, "n_codes"],
                 "Age": d.get("Age"), "Sex": d.get("Sex"),
                 "Rx": d.get("Rx"), "Hx": d.get("Hx"), "Sx": d.get("Sx")})
pd.DataFrame(rows).to_csv(R / "phase4_5A_georgia_record_sample.csv", index=False, encoding="utf-8-sig")

summary = {
    "Rx_values": dict(collections.Counter(d.get("Rx") for d in meta.values())),
    "Hx_values": dict(collections.Counter(d.get("Hx") for d in meta.values())),
    "Sx_values": dict(collections.Counter(d.get("Sx") for d in meta.values())),
    "age_nan": sum(1 for d in meta.values() if str(d.get("Age", "")).strip().lower() in ("nan", "", "unknown")),
    "n": len(meta),
}
(R / "phase4_5A_georgia_metadata_summary.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print("sample written")
