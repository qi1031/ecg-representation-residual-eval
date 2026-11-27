# -*- coding: utf-8 -*-
"""Phase 4.5A.1：样本对账、质量交集、重复组与 master manifest。"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "reports"

sig = pd.read_csv(R / "phase4_5A_georgia_signal_records.csv", encoding="utf-8-sig")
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

df = sig.merge(rec[["record_id", "codes", "n_codes", "n_raw", "age", "sex"]],
               on="record_id", how="left")
df["code_list"] = df.codes.fillna("").apply(lambda s: [c for c in str(s).split(",") if c])
df["cd_positive"] = df.code_list.apply(lambda x: bool(set(x) & CD))
df["ambiguous_code"] = df.code_list.apply(lambda x: bool(set(x) & AMB))
df["definite_noncd"] = df.code_list.apply(lambda x: bool(set(x) & DEF))
df["nonspecific_only"] = df.code_list.apply(
    lambda x: (not bool(set(x) & CD)) and (not bool(set(x) & AMB))
    and (not bool(set(x) & DEF)) and bool(set(x) & NONSPEC))
df["sr_only"] = df.code_list.apply(lambda x: set(x) == {"426783006"})
df["rhythm_only"] = df.code_list.apply(lambda x: set(x) <= rhythm)

df["is_5s"] = df.n_samples < 5000
df["bad_lead"] = df.zero_leads > 0
df["saturation"] = df.saturated_samples > 0
df["quality_flag_any"] = df[["is_5s", "bad_lead", "saturation"]].any(axis=1)
df["scope_Aprime"] = df.cd_positive | (
    (~df.cd_positive) & (~df.ambiguous_code) & df.definite_noncd & (~df.sr_only))
df["quality_included"] = df.scope_Aprime & (~df.quality_flag_any)

groups = {}
for h, g in df.dropna(subset=["signal_sha1"]).groupby("signal_sha1"):
    if len(g) > 1:
        gid = "DUP_" + str(len(groups) + 1).zfill(3)
        for rid in g.record_id:
            groups[rid] = gid
df["exact_duplicate_group"] = df.record_id.map(groups).fillna("")
df["duplicate_hash_type"] = df.exact_duplicate_group.apply(
    lambda g: "raw_int16_sha1" if g else "")

conflict = set()
for gid, g in df[df.exact_duplicate_group != ""].groupby("exact_duplicate_group"):
    if len(set(g.cd_positive)) > 1 or len(set(tuple(sorted(x)) for x in g.code_list)) > 1:
        conflict |= set(g.record_id)
df["label_conflict"] = df.record_id.isin(conflict)

df = df.sort_values("record_id").reset_index(drop=True)
selected = set()
for gid, g in df[df.quality_included].groupby("exact_duplicate_group", dropna=False):
    if gid == "":
        selected |= set(g.record_id)
    else:
        pos = g[g.cd_positive]
        selected.add((pos if len(pos) else g).record_id.iloc[0])
df["final_candidate_included"] = df.record_id.isin(selected) & df.quality_included


def reason(r):
    if r.final_candidate_included:
        return "included"
    if not r.scope_Aprime:
        if r.cd_positive:
            return "unexpected"
        if r.ambiguous_code:
            return "not_scope:ambiguous_code"
        if r.sr_only:
            return "not_scope:isolated_sinus_rhythm"
        if r.nonspecific_only:
            return "not_scope:nonspecific_only"
        return "not_scope:no_definite_noncd"
    flags = [n for n, v in (("5s", r.is_5s), ("bad_lead", r.bad_lead),
                            ("saturation", r.saturation)) if v]
    if flags:
        return "quality:" + "+".join(flags)
    if r.exact_duplicate_group and not r.final_candidate_included:
        return "duplicate_non_representative"
    return "excluded_unknown"


df["final_exclusion_reason"] = df.apply(reason, axis=1)
cols = ["record_id", "codes", "cd_positive", "ambiguous_code", "scope_Aprime",
        "is_5s", "bad_lead", "saturation", "exact_duplicate_group",
        "duplicate_hash_type", "label_conflict", "quality_included",
        "final_candidate_included", "final_exclusion_reason", "signal_sha1",
        "age", "sex", "n_codes", "n_raw"]
out = df[cols].rename(columns={"codes": "original_dx_codes",
                               "cd_positive": "CD_label",
                               "ambiguous_code": "ambiguous_code_flag",
                               "scope_Aprime": "scope_Aprime_flag"})
out.to_csv(R / "phase4_5A1_record_cohort_reconciliation.csv", index=False,
           encoding="utf-8-sig")

q = df[["record_id", "is_5s", "bad_lead", "saturation", "quality_flag_any",
        "scope_Aprime", "quality_included", "final_exclusion_reason"]].copy()
q.to_csv(R / "phase4_5A1_quality_overlap.csv", index=False, encoding="utf-8-sig")

drows = []
for gid, g in df[df.exact_duplicate_group != ""].groupby("exact_duplicate_group"):
    sel = g[g.final_candidate_included].record_id.tolist()
    drows.append({
        "group_id": gid, "n_records": len(g),
        "group_sha1": g.signal_sha1.iloc[0],
        "duplicate_hash_type": "raw_int16_sha1",
        "record_ids": "|".join(g.record_id),
        "cd_status": "|".join("CD+" if v else "CD-" for v in g.cd_positive),
        "codes": "|".join(",".join(x) for x in g.code_list),
        "label_conflict": bool(g.label_conflict.any()),
        "n_in_scope_Aprime": int(g.scope_Aprime.sum()),
        "n_quality_included": int(g.quality_included.sum()),
        "quality_excluded_ids": "|".join(g[~g.quality_included].record_id),
        "selected_record": "|".join(sel),
        "n_redundant_total": len(g) - 1,
        "n_redundant_within_quality": max(int(g.quality_included.sum()) - 1, 0),
        "net_reduction_contribution": max(int(g.quality_included.sum()) - 1, 0),
    })
pd.DataFrame(drows).to_csv(R / "phase4_5A1_duplicate_audit.csv", index=False,
                           encoding="utf-8-sig")

summary = {
    "n_records": len(df),
    "n_cd_positive": int(df.cd_positive.sum()),
    "n_scope_Aprime": int(df.scope_Aprime.sum()),
    "n_scope_Aprime_positive": int((df.scope_Aprime & df.cd_positive).sum()),
    "n_scope_Aprime_negative": int((df.scope_Aprime & ~df.cd_positive).sum()),
    "n_quality_included": int(df.quality_included.sum()),
    "n_quality_included_positive": int((df.quality_included & df.cd_positive).sum()),
    "n_quality_included_negative": int((df.quality_included & ~df.cd_positive).sum()),
    "n_final_included": int(df.final_candidate_included.sum()),
    "n_final_positive": int((df.final_candidate_included & df.cd_positive).sum()),
    "n_final_negative": int((df.final_candidate_included & ~df.cd_positive).sum()),
    "n_quality_flagged_total": int(df.quality_flag_any.sum()),
    "n_quality_flagged_in_scopeAprime": int((df.quality_flag_any & df.scope_Aprime).sum()),
    "quality_intersections": {
        "5s_and_bad": int((df.is_5s & df.bad_lead).sum()),
        "5s_and_sat": int((df.is_5s & df.saturation).sum()),
        "bad_and_sat": int((df.bad_lead & df.saturation).sum()),
        "all_three": int((df.is_5s & df.bad_lead & df.saturation).sum()),
    },
    "n_duplicate_groups": int(df[df.exact_duplicate_group != ""].exact_duplicate_group.nunique()),
    "n_records_in_duplicate_groups": int((df.exact_duplicate_group != "").sum()),
    "total_redundant_records": int(sum(d["n_redundant_total"] for d in drows)),
    "redundant_records_excluded_by_quality_or_scope": int(
        sum(d["n_redundant_total"] for d in drows)
        - sum(d["n_redundant_within_quality"] for d in drows)),
    "net_dedup_reduction": int(sum(d["n_redundant_within_quality"] for d in drows)),
    "n_label_conflict_records": int(df.label_conflict.sum()),
    "n_duplicate_groups_with_conflict": int(sum(1 for d in drows if d["label_conflict"])),
    "final_reason_counts": df.final_exclusion_reason.value_counts().to_dict(),
    "closure": {
        "included_plus_excluded": int(df.final_candidate_included.sum()
                                      + (~df.final_candidate_included).sum()),
        "unique_records": int(df.record_id.nunique()),
    },
}
(R / "phase4_5A1_cohort_reconciliation_summary.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({k: v for k, v in summary.items() if not isinstance(v, dict)},
                 ensure_ascii=False, indent=2))

