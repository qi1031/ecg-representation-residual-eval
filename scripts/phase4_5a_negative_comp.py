# -*- coding: utf-8 -*-
"""Phase 4.5A：阴性构成统计（节律/技术-only、非特异-only、歧义-only）。"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parents[1] / "reports"
rec = pd.read_csv(R / "phase4_5A_georgia_record_codes.csv", encoding="utf-8-sig")
mp = pd.read_csv(R / "phase4_5A_georgia_cd_mapping.csv", encoding="utf-8-sig")
CD = set(mp[mp.classification == "CD-positive"].snomed_code.astype(str))
AMB = set(mp[mp.classification == "ambiguous"].snomed_code.astype(str))
DEF = set(mp[(mp.classification == "non-CD") & (mp.mapping_confidence == "high")].snomed_code.astype(str))
NONSPEC = set(mp[(mp.classification == "non-CD") & (mp.mapping_confidence == "medium")].snomed_code.astype(str))
rhythm = set("426783006 426177001 427084000 164889003 164890007 284470004 17338001 "
             "426761007 713422000 426664006 426995002 426648003 195101003 164896001 "
             "195080001 63593006 11157007 251180001 81898007 426627000 427393009 "
             "251268003 251266004 251139008".split())
rec["cl"] = rec.codes.fillna("").apply(lambda s: [c for c in str(s).split(",") if c])
out = {
    "n_records": len(rec),
    "n_no_cd": int(rec.cl.apply(lambda x: not (set(x) & CD)).sum()),
    "n_only_sinus_rhythm": int(rec.cl.apply(lambda x: set(x) == {"426783006"}).sum()),
    "n_only_rhythm_or_technical": int(rec.cl.apply(lambda x: set(x) <= rhythm).sum()),
    "n_only_ambiguous_no_cd": int(rec.cl.apply(lambda x: (not (set(x) & CD)) and bool(set(x) & AMB) and not bool(set(x) & DEF)).sum()),
    "n_only_nonspecific_no_cd": int(rec.cl.apply(lambda x: (not (set(x) & CD)) and not bool(set(x) & AMB) and not bool(set(x) & DEF) and bool(set(x) & NONSPEC)).sum()),
    "n_with_definite_noncd": int(rec.cl.apply(lambda x: bool(set(x) & DEF)).sum()),
}
(R / "phase4_5A_georgia_negative_composition.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print("negative composition written")
