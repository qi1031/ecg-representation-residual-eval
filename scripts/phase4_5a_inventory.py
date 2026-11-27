# -*- coding: utf-8 -*-
"""Phase 4.5A：Georgia 编码与记录盘点（只读）。"""
from __future__ import annotations

import collections
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
G = Path(__file__).resolve().parents[1] / "data" / "raw" / "georgia"
R = ROOT / "reports"

scored = pd.read_csv(ROOT / "data/phase0/dx_mapping_scored.csv", encoding="utf-8-sig")
unscored = pd.read_csv(ROOT / "data/phase0/dx_mapping_unscored.csv", encoding="utf-8-sig")
scored["_table"] = "scored"
unscored["_table"] = "unscored"
mapdf = pd.concat([scored, unscored], ignore_index=True)
mapdf.columns = [c.strip() for c in mapdf.columns]
mapdf["SNOMED CT Code"] = mapdf["SNOMED CT Code"].astype(str).str.strip()
m = mapdf.drop_duplicates("SNOMED CT Code").set_index("SNOMED CT Code")

recs = {}
for p in sorted(G.glob("*.hea")):
    lines = p.read_text(encoding="latin-1").splitlines()
    meta = {}
    for ln in lines:
        if ln.startswith("#"):
            k, _, v = ln[1:].partition(":")
            meta[k.strip()] = v.strip()
    codes_raw = [c.strip() for c in meta.get("Dx", "").split(",") if c.strip()]
    recs[p.stem] = {"codes_raw": codes_raw, "codes": sorted(set(codes_raw)),
                    "age": meta.get("Age"), "sex": meta.get("Sex")}

occur = collections.Counter()
reccount = collections.Counter()
for r in recs.values():
    for c in r["codes_raw"]:
        occur[c] += 1
    for c in r["codes"]:
        reccount[c] += 1

rows = []
for code in sorted(set(occur) | set(reccount)):
    if code in m.index:
        row = m.loc[code]
        rows.append({
            "snomed_code": code,
            "description": row.get("Dx"),
            "abbreviation": row.get("Abbreviation"),
            "mapping_table": row.get("_table"),
            "code_source": "Georgia .hea #Dx; description/count from dx_mapping_scored/unscored.csv",
            "occurrence_count": int(occur[code]),
            "record_count_dedup": int(reccount[code]),
            "georgia_official_count": row.get("Georgia"),
            "ptbxl_count": row.get("PTB-XL"),
            "cpsc": row.get("CPSC"),
            "cpsc_extra": row.get("CPSC-Extra"),
            "stpetersburg": row.get("StPetersburg"),
            "ptb": row.get("PTB"),
            "notes": row.get("Notes"),
        })
    else:
        rows.append({"snomed_code": code, "description": None, "abbreviation": None,
                     "mapping_table": None, "code_source": "Georgia .hea #Dx; no mapping description",
                     "occurrence_count": int(occur[code]),
                     "record_count_dedup": int(reccount[code])})

inv = pd.DataFrame(rows).sort_values("record_count_dedup", ascending=False)
inv.to_csv(R / "phase4_5A_georgia_code_inventory.csv", index=False, encoding="utf-8-sig")

# 记录级统计
n_records = len(recs)
n_codes = [len(r["codes"]) for r in recs.values()]
n_raw = [len(r["codes_raw"]) for r in recs.values()]
summary = {
    "n_records": n_records,
    "n_records_with_any_dx": sum(1 for r in recs.values() if r["codes"]),
    "n_records_without_dx": sum(1 for r in recs.values() if not r["codes"]),
    "n_distinct_codes": int(inv.shape[0]),
    "n_codes_in_official_mapping": int(inv.description.notna().sum()),
    "n_codes_not_in_mapping": int(inv.description.isna().sum()),
    "codes_not_in_mapping": inv.loc[inv.description.isna(), "snomed_code"].tolist(),
    "records_by_n_codes": dict(sorted(collections.Counter(n_codes).items())),
    "records_with_intra_record_duplicate_codes": sum(1 for x, y in zip(n_codes, n_raw) if x != y),
    "n_raw_code_occurrences": int(sum(n_raw)),
    "n_dedup_code_occurrences": int(sum(n_codes)),
    "codes_georgia_count_mismatch": inv.loc[
        inv.georgia_official_count.notna()
        & (inv.georgia_official_count.astype(float) != inv.record_count_dedup), 
        ["snomed_code", "description", "record_count_dedup", "georgia_official_count"]].to_dict("records"),
    "age_parse": {
        "missing_or_nan": sum(1 for r in recs.values() if str(r["age"]).strip().lower() in ("nan", "", "unknown")),
        "n": n_records,
    },
    "sex_counts": dict(collections.Counter(str(r["sex"]).strip() for r in recs.values())),
}
(R / "phase4_5A_georgia_code_summary.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
pd.DataFrame([{"record_id": k, "codes": ",".join(v["codes"]),
               "n_codes": len(v["codes"]), "n_raw": len(v["codes_raw"]),
               "age": v["age"], "sex": v["sex"]} for k, v in recs.items()]).to_csv(
    R / "phase4_5A_georgia_record_codes.csv", index=False, encoding="utf-8-sig")
print("inventory written")
