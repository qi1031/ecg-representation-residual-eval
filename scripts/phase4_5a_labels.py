# -*- coding: utf-8 -*-
"""Phase 4.5A：Georgia CD 编码分类与候选标签范围（只读）。"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "reports"

inv = pd.read_csv(R / "phase4_5A_georgia_code_inventory.csv", encoding="utf-8-sig")
rec = pd.read_csv(R / "phase4_5A_georgia_record_codes.csv", encoding="utf-8-sig")
rec["code_list"] = rec.codes.fillna("").apply(lambda s: [c for c in str(s).split(",") if c])

CD_POS = {
    "270492004": ("1AVB", "_AVB", "first-degree AV block is a PTB-XL CD subclass"),
    "195042002": ("2AVB", "_AVB", "second-degree AV block is a PTB-XL CD subclass"),
    "27885002": ("3AVB", "_AVB", "complete heart block is third-degree AV block (PTB-XL CD)"),
    "164909002": ("CLBBB", "CLBBB", "complete left bundle branch block"),
    "251120003": ("ILBBB", "ILBBB", "incomplete left bundle branch block"),
    "59118001": ("CRBBB", "CRBBB", "RBBB is scored as CRBBB in the Challenge 2020 mapping"),
    "713427006": ("CRBBB", "CRBBB", "complete right bundle branch block"),
    "713426002": ("IRBBB", "IRBBB", "incomplete right bundle branch block"),
    "445118002": ("LAFB", "LAFB/LPFB", "left anterior fascicular block"),
    "445211001": ("LPFB", "LAFB/LPFB", "left posterior fascicular block"),
    "698252002": ("IVCD", "IVCD", "non-specific intraventricular conduction disturbance"),
    "74390002": ("WPW", "WPW", "Wolff-Parkinson-White pattern is a PTB-XL CD subclass"),
}
AMBIG = {
    "6374002": "generic bundle branch block; subtype (left/right, complete/incomplete) unknown",
    "233917008": "generic AV block; grade unknown",
    "195060002": "ventricular pre-excitation; WPW not confirmed",
    "49578007": "shortened PR interval; possible pre-excitation, not a CD diagnosis",
    "251268003": "atrial pacing pattern; pacing artefact, not a conduction diagnosis",
    "251266004": "ventricular pacing pattern; wide QRS due to pacing, not a CD diagnosis",
}
DEF_NONCD = {
    "426783006", "426177001", "427084000", "164889003", "164890007", "284470004",
    "17338001", "426761007", "713422000", "426664006", "426995002", "426648003",
    "195101003", "164896001", "195080001", "63593006", "11157007", "251180001",
    "81898007", "426627000", "427393009", "164884008",
    "425623009", "426434006", "425419005", "164865005", "413444003",
    "164873001", "89792004", "266249003", "67741000119109", "253352002",
    "253339007", "195126007",
    "39732003", "47665007", "164931005", "429622005", "59931005",
}
NONSPEC = {
    "164934002", "428750005", "111975006", "164930006", "164917005", "251146004",
    "164921003", "55930002", "428417006", "251139008",
}

rows = []
for _, r in inv.iterrows():
    code = str(r.snomed_code)
    if code in CD_POS:
        ptb, sub, reason = CD_POS[code]
        cls, conf = "CD-positive", "high"
    elif code in AMBIG:
        ptb, sub, reason = "possible CD / not mapped", "", AMBIG[code]
        cls, conf = "ambiguous", "low"
    elif code in DEF_NONCD:
        ptb, sub, reason = "not CD", "", "definite alternative diagnosis; no CD semantics"
        cls, conf = "non-CD", "high"
    else:
        ptb, sub, reason = "not CD", "", "non-specific descriptor; no CD semantics"
        cls, conf = "non-CD", "medium"
    rows.append({"snomed_code": code, "description": r.description,
                 "occurrence_count": int(r.occurrence_count),
                 "record_count_dedup": int(r.record_count_dedup),
                 "classification": cls, "ptbxl_cd_equivalent": ptb,
                 "ptbxl_cd_subclass": sub,
                 "mapping_source": "Challenge 2020 mapping CSV + PTB-XL scp_statements.csv",
                 "mapping_confidence": conf, "decision_reason": reason})
mp = pd.DataFrame(rows)
mp.to_csv(R / "phase4_5A_georgia_cd_mapping.csv", index=False, encoding="utf-8-sig")

cd = set(CD_POS)
amb = set(AMBIG)
defn = DEF_NONCD
nons = NONSPEC
assert cd | amb | defn | nons == set(mp.snomed_code), (cd | amb | defn | nons) ^ set(mp.snomed_code)


def flags(codes):
    s = set(codes)
    return {
        "cd": bool(s & cd), "amb": bool(s & amb),
        "def_noncd": bool(s & defn), "nonspec": bool(s & nons),
        "all_def_noncd": bool(s) and s <= defn,
    }


f = rec.code_list.apply(flags).apply(pd.Series)
rec = pd.concat([rec, f], axis=1)

scopes = {
    "Scope A (strict positives; negatives with >=1 definite non-CD, no ambiguous)":
        rec[(rec.cd) | ((~rec.cd) & (~rec.amb) & (rec.def_noncd))],
    "Scope B (strict positives; any valid code and no CD)":
        rec[(rec.cd) | (~rec.cd)],
    "Scope C (strict positives; all codes definite non-CD)":
        rec[(rec.cd) | ((~rec.cd) & (~rec.amb) & (rec.all_def_noncd))],
}
out = []
for name, d in scopes.items():
    pos = d[d.cd]
    neg = d[~d.cd]
    out.append({"scope": name, "n_records": len(d),
                "n_cd_positive_records": len(pos), "n_cd_negative_records": len(neg),
                "n_cd_positive_patients": "unknown (no patient ID)",
                "n_cd_negative_patients": "unknown (no patient ID)",
                "n_excluded_records": len(rec) - len(d),
                "exclusion_reason": "ambiguous-only / non-specific-only / no valid negative profile"})
la = pd.DataFrame(out)
la.to_csv(R / "phase4_5A_georgia_label_audit.csv", index=False, encoding="utf-8-sig")

ext = cd | {"6374002", "233917008"}
pos_ext = rec.code_list.apply(lambda x: bool(set(x) & ext))
summary = {
    "n_cd_positive_codes_strict": len(cd),
    "n_ambiguous_codes": len(amb),
    "n_noncd_definite_codes": len(defn),
    "n_noncd_nonspecific_codes": len(nons),
    "n_records_strict_cd_positive": int(rec.cd.sum()),
    "n_records_extended_cd_positive_sensitivity": int(pos_ext.sum()),
    "n_records_with_ambiguous_no_strict_cd": int(((~rec.cd) & rec.amb).sum()),
    "n_records_only_nonspecific_no_cd": int(((~rec.cd) & (~rec.amb) & (~rec.def_noncd) & rec.nonspec).sum()),
    "n_records_multilabel_positive": int((rec.cd & rec.code_list.apply(lambda x: len(set(x) & cd) > 1)).sum()),
    "scopes": out,
    "patient_id_available": False,
}
(R / "phase4_5A_georgia_label_summary.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print("labels written")

