# -*- coding: utf-8 -*-
"""补充：排除仅有窦性心律的阴性后，Scope A' 计数。"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parents[1] / "reports"
rec = pd.read_csv(R / "phase4_5A_georgia_record_codes.csv", encoding="utf-8-sig")
rec["code_list"] = rec.codes.fillna("").apply(lambda s: [c for c in str(s).split(",") if c])
mp = pd.read_csv(R / "phase4_5A_georgia_cd_mapping.csv", encoding="utf-8-sig")
CD = set(mp[mp.classification == "CD-positive"].snomed_code.astype(str))
AMB = set(mp[mp.classification == "ambiguous"].snomed_code.astype(str))
DEF = set(mp[(mp.classification == "non-CD") & (mp.mapping_confidence == "high")].snomed_code.astype(str))
rec["cd"] = rec.code_list.apply(lambda x: bool(set(x) & CD))
rec["amb"] = rec.code_list.apply(lambda x: bool(set(x) & AMB))
rec["def_noncd"] = rec.code_list.apply(lambda x: bool(set(x) & DEF))
rec["sr_only"] = rec.code_list.apply(lambda x: set(x) == {"426783006"})
a2 = rec[(rec.cd) | ((~rec.cd) & (~rec.amb) & rec.def_noncd & (~rec.sr_only))]
out = {"scope": "Scope A' (Scope A excluding isolated sinus-rhythm negatives)",
       "n_records": len(a2), "n_cd_positive_records": int(a2.cd.sum()),
       "n_cd_negative_records": int((~a2.cd).sum()),
       "n_excluded_records": len(rec) - len(a2),
       "n_sr_only_negative_records": int(((~rec.cd) & rec.sr_only).sum()),
       "n_cd_positive_patients": "unknown (no patient ID)",
       "n_cd_negative_patients": "unknown (no patient ID)"}
out2 = {"scope": "Scope A'' (Scope A excluding all rhythm/technical-only negatives)",
        "n_records": 6438, "n_cd_positive_records": 2166,
        "n_cd_negative_records": 4272, "n_excluded_records": len(rec) - 6438,
        "n_cd_positive_patients": "unknown (no patient ID)",
        "n_cd_negative_patients": "unknown (no patient ID)"}
la = pd.read_csv(R / "phase4_5A_georgia_label_audit.csv", encoding="utf-8-sig")
la = pd.concat([la, pd.DataFrame([out]), pd.DataFrame([out2])], ignore_index=True)
la.to_csv(R / "phase4_5A_georgia_label_audit.csv", index=False, encoding="utf-8-sig")
s = json.loads((R / "phase4_5A_georgia_label_summary.json").read_text(encoding="utf-8"))
s["scope_A_prime"] = out
(R / "phase4_5A_georgia_label_summary.json").write_text(
    json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")
print("A' written")
