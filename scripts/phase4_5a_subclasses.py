# -*- coding: utf-8 -*-
"""Phase 4.5A：CD 亚类计数、去重后 scope 与阴性构成。"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "reports"
rec = pd.read_csv(R / "phase4_5A_georgia_record_codes.csv", encoding="utf-8-sig")
sig = pd.read_csv(R / "phase4_5A_georgia_signal_records.csv", encoding="utf-8-sig")
rec["code_list"] = rec.codes.fillna("").apply(lambda s: [c for c in str(s).split(",") if c])
sig["code_list"] = sig.record_id.map(dict(zip(rec.record_id, rec.code_list)))

AVB = {"270492004", "195042002", "27885002"}
BBB = {"164909002", "251120003", "59118001", "713427006", "713426002"}
FASC = {"445118002", "445211001"}
IVCD = {"698252002"}
WPW = {"74390002"}
CD = AVB | BBB | FASC | IVCD | WPW
AMB = {"6374002", "233917008", "195060002", "49578007", "251268003", "251266004"}

rec["cd"] = rec.code_list.apply(lambda x: bool(set(x) & CD))
rec["amb"] = rec.code_list.apply(lambda x: bool(set(x) & AMB))
out = {
    "n_cd_any": int(rec.cd.sum()),
    "n_avb": int(rec.code_list.apply(lambda x: bool(set(x) & AVB)).sum()),
    "n_bbb": int(rec.code_list.apply(lambda x: bool(set(x) & BBB)).sum()),
    "n_fascicular": int(rec.code_list.apply(lambda x: bool(set(x) & FASC)).sum()),
    "n_ivcd": int(rec.code_list.apply(lambda x: bool(set(x) & IVCD)).sum()),
    "n_wpw": int(rec.code_list.apply(lambda x: bool(set(x) & WPW)).sum()),
    "n_cd_and_other_code": int(rec[rec.cd].code_list.apply(lambda x: len(set(x) - CD) > 0).sum()),
    "n_cd_only": int(rec[rec.cd].code_list.apply(lambda x: len(set(x) - CD) == 0).sum()),
    "n_cd_plus_ambiguous": int((rec.cd & rec.amb).sum()),
    "n_records_sinus_rhythm_only": int(rec.code_list.apply(lambda x: set(x) == {"426783006"}).sum()),
}
# 去重：每个 SHA1 组保留一条（优先 CD 阳性；否则第一条）
sig2 = sig.copy()
sig2["keep"] = False
for _, g in sig2.groupby("signal_sha1"):
    if len(g) == 1:
        sig2.loc[g.index, "keep"] = True
    else:
        pos = g[g.code_list.apply(lambda x: bool(set(x) & CD))]
        sig2.loc[(pos if len(pos) else g).index[0], "keep"] = True
ded = sig2[sig2.keep].copy()
out["n_unique_signals"] = int(len(ded))
out["n_unique_signals_cd_positive"] = int(ded.code_list.apply(lambda x: bool(set(x) & CD)).sum())
# Scope A 去重
ded["cd"] = ded.code_list.apply(lambda x: bool(set(x) & CD))
ded["amb"] = ded.code_list.apply(lambda x: bool(set(x) & AMB))
defn = set()
for c in rec.code_list:
    defn |= set(c)
defn -= CD | AMB
# 重新读取分类以得到 definite 集合
mp = pd.read_csv(R / "phase4_5A_georgia_cd_mapping.csv", encoding="utf-8-sig")
DEF = set(mp[mp.classification == "non-CD"].snomed_code.astype(str)) - set(mp[(mp.classification == "non-CD") & (mp.mapping_confidence == "medium")].snomed_code.astype(str))
ded["def_noncd"] = ded.code_list.apply(lambda x: bool(set(x) & DEF))
scopeA = ded[(ded.cd) | ((~ded.cd) & (~ded.amb) & (ded.def_noncd))]
out["scopeA_dedup_records"] = int(len(scopeA))
out["scopeA_dedup_pos"] = int(scopeA.cd.sum())
out["scopeA_dedup_neg"] = int((~scopeA.cd).sum())
# 阴性中仅窦性心律的比例
neg = rec[(~rec.cd) & (~rec.amb)]
out["n_scopeA_neg"] = int(((~rec.cd) & (~rec.amb) & rec.code_list.apply(lambda x: bool(set(x) & DEF))).sum())
out["n_scopeA_neg_sinus_only"] = int(((~rec.cd) & (~rec.amb) & rec.code_list.apply(lambda x: set(x) == {"426783006"})).sum())
(R / "phase4_5A_georgia_cd_subclass_counts.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print("subclass written")
