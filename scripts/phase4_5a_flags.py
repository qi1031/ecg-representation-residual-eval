# -*- coding: utf-8 -*-
"""Phase 4.5A：质量异常记录清单与重复组标签状态。"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parents[1] / "reports"
sig = pd.read_csv(R / "phase4_5A_georgia_signal_records.csv", encoding="utf-8-sig")
rec = pd.read_csv(R / "phase4_5A_georgia_record_codes.csv", encoding="utf-8-sig")
mapdf = pd.read_csv(R / "phase4_5A_georgia_cd_mapping.csv", encoding="utf-8-sig")
CD = set(mapdf[mapdf.classification == "CD-positive"].snomed_code.astype(str))
code_map = dict(zip(rec.record_id, rec.codes.fillna("")))
rec["cd"] = rec.codes.fillna("").apply(lambda s: bool(set(str(s).split(",")) & CD))

zero = sig[sig.zero_leads > 0][["record_id", "zero_leads", "constant_leads", "n_samples"]]
sat = sig[sig.saturated_samples > 0][["record_id", "saturated_samples", "raw_min", "raw_max"]]
short = sig[sig.duration_sec < 10][["record_id", "n_samples", "duration_sec"]]
dup = sig.dropna(subset=["signal_sha1"]).groupby("signal_sha1")["record_id"].apply(list)
dup = {k: v for k, v in dup.items() if len(v) > 1}
dup_rows = []
for ids in dup.values():
    dup_rows.append({"records": "|".join(ids),
                     "cd_status": "|".join("CD+" if rec.set_index("record_id").loc[i, "cd"] else "CD-" for i in ids),
                     "codes": "|".join(code_map.get(i, "") for i in ids)})
out = {
    "zero_lead_records": zero.to_dict("records"),
    "saturation_records": sat.to_dict("records"),
    "short_records": short.to_dict("records"),
    "duplicate_groups": dup_rows,
    "n_dup_groups_mixed_cd_status": sum(1 for r in dup_rows if len(set(r["cd_status"].split("|"))) > 1),
}
(R / "phase4_5A_georgia_quality_flags.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print("flags written")
