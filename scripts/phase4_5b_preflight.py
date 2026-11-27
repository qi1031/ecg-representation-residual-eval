# -*- coding: utf-8 -*-
"""Phase 4.5B Preflight：样本、header、模型资产与输入维度。"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from src.dl.models import build_model  # noqa: E402

OUT = ROOT / "outputs/phase4_5_georgia_cd"
for d in ("preprocessed", "predictions", "metrics", "bootstrap", "logs", "manifests"):
    (OUT / d).mkdir(parents=True, exist_ok=True)
R = ROOT / "reports"
G = Path(__file__).resolve().parents[1] / "data" / "raw" / "georgia"
EXT = ROOT / "data/phase4_5A1_georgia_header_staging/extracted_headers"
CK = ROOT / "outputs/phase3_final_test/checkpoints"
SEEDS = (20251019, 20251020, 20251021)


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


errors = []
cohort = pd.read_csv(R / "phase4_5A1_record_cohort_reconciliation.csv", encoding="utf-8-sig")
final = cohort[cohort.final_candidate_included.astype(bool)].copy()
checks = {"n_final": len(final), "n_positive": int(final.CD_label.sum()),
          "n_negative": int((~final.CD_label).sum()),
          "n_unique_ids": int(final.record_id.nunique())}
for k, expv in (("n_final", 7464), ("n_positive", 2129), ("n_negative", 5335), ("n_unique_ids", 7464)):
    if checks[k] != expv:
        errors.append(f"{k}={checks[k]} expected {expv}")

lst = final[["record_id", "CD_label"]].sort_values("record_id").reset_index(drop=True)
lst.to_csv(OUT / "manifests/final_test_list.csv", index=False, encoding="utf-8-sig")
lst_hash = sha(OUT / "manifests/final_test_list.csv")

cmp = pd.read_csv(R / "phase4_5A1_header_comparison.csv", encoding="utf-8-sig",
                  usecols=["record_id", "lead_local", "gain_official", "baseline_official",
                           "official_checksum_matches_local_raw", "fmt_official"])
sub = cmp[cmp.record_id.isin(final.record_id)]
pad = sum(not (EXT / f"g{int(r[1:])//1000+1 if int(r[1:])<10000 else 11}" / f"{r}.hea").exists()
          for r in final.record_id)
header_checks = {"n_records": int(sub.record_id.nunique()), "n_lead_rows": len(sub),
                 "all_gain_1000": bool((sub.gain_official == 1000.0).all()),
                 "all_baseline_0": bool((sub.baseline_official == 0.0).all()),
                 "all_checksum_match": bool(sub.official_checksum_matches_local_raw.all()),
                 "n_missing_official_headers": int(pad)}
if header_checks["n_records"] != 7464 or header_checks["n_lead_rows"] != 7464 * 12:
    errors.append(f"header coverage {header_checks}")
if not all((header_checks["all_gain_1000"], header_checks["all_baseline_0"],
            header_checks["all_checksum_match"])):
    errors.append("header calibration/checksum check failed")

# 模型资产（仅 CD）
fa = pd.read_csv(R / "phase4_5A1_frozen_asset_sha256.csv", encoding="utf-8-sig")
cd = fa[fa.task == "CD"].copy()
model_checks = []
for _, r in cd.iterrows():
    p = CK / r.file
    model_checks.append({"model": r.model, "seed": int(r.seed), "file": r.file,
                         "exists": p.exists(),
                         "sha_match": bool(p.exists() and sha(p) == r.sha256_manifest)})
if not all(x["exists"] and x["sha_match"] for x in model_checks):
    errors.append("model asset missing/hash mismatch")
pd.DataFrame(model_checks).to_csv(OUT / "manifests/cd_model_asset_check.csv",
                                  index=False, encoding="utf-8-sig")

exp = yaml.safe_load((ROOT / "configs/phase2.yaml").read_text(encoding="utf-8"))
dim_checks = []
for seed in SEEDS:
    for arch, emb_dim in (("resnet", 256), ("tcn", 64)):
        for grp, exp_dim in (("C-only", emb_dim), ("C+A+B", emb_dim + 34 + 24 + 4)):
            hp = CK / f"CD_{seed}_{grp.replace('+','')}_{arch}_head.pt"
            hk = torch.load(hp, map_location="cpu", weights_only=False)
            in_dim = int(hk["state_dict"]["net.0.weight"].shape[1])
            dim_checks.append({"seed": seed, "arch": arch, "group": grp,
                               "head_in_dim": in_dim, "expected": exp_dim,
                               "ok": in_dim == exp_dim, "has_preproc": "preproc" in hk})
            if in_dim != exp_dim or "preproc" not in hk:
                errors.append(f"head dim/preproc {seed} {arch} {grp}: {in_dim} vs {exp_dim}")
        cp = CK / f"CD_{seed}_Corig_{arch}.pt"
        ck = torch.load(cp, map_location="cpu", weights_only=False)
        if len(ck.get("norm_mean", [])) != 12 or len(ck.get("norm_std", [])) != 12:
            errors.append(f"C-original norm stats {seed} {arch}")
        model = build_model(arch, exp["models"][arch])
        model.load_state_dict(ck["state_dict"])
        del model
pd.DataFrame(dim_checks).to_csv(OUT / "manifests/head_dim_check.csv",
                                index=False, encoding="utf-8-sig")

hgb_checks = []
for seed in SEEDS:
    for grp, n in (("A", 34), ("B", 24), ("AB", 58)):
        obj = joblib.load(CK / f"CD_{seed}_{grp}_hgb.joblib")
        got = int(obj["model"].n_features_in_)
        hgb_checks.append({"seed": seed, "group": grp, "n_features": got,
                           "expected": n, "ok": got == n,
                           "threshold": float(obj["threshold"])})
        if got != n:
            errors.append(f"HGB dim {seed} {grp}")
pd.DataFrame(hgb_checks).to_csv(OUT / "manifests/hgb_dim_check.csv",
                                index=False, encoding="utf-8-sig")

A = pd.read_parquet(ROOT / "data/phase1/features_A.parquet")
B = pd.read_parquet(ROOT / "data/phase1/features_B.parquet")
feat_checks = {"A_cols": A.columns.tolist(), "B_cols": B.columns.tolist(),
               "n_A": A.shape[1], "n_B": B.shape[1]}
if A.shape[1] != 34 or B.shape[1] != 24:
    errors.append("feature columns")

audit = {
    "final_list_sha256": lst_hash,
    "cohort": checks,
    "header": header_checks,
    "model_assets": {"n": len(model_checks),
                     "n_ok": sum(x["exists"] and x["sha_match"] for x in model_checks)},
    "head_dims": dim_checks,
    "hgb_dims": hgb_checks,
    "feature_columns": feat_checks,
    "feature_pipeline_facts": {
        "A": "resample to 250 Hz -> 0.5-40 Hz Butterworth -> delineation -> morphology",
        "B": "raw 250 Hz resampled signal -> Welch/db4 (0.5-45 Hz bands; NOT 0.5-40 filtered)",
        "deep": "resample to 250 Hz -> 0.5-40 Hz Butterworth -> checkpoint norm_mean/std -> (12,2500)",
        "discrepancy_note": "paper Methods says spectral features use 0.5-40 Hz band-pass; actual code computes B on raw 250 Hz resampled signal. Use actual code; flag paper text in update plan.",
    },
    "errors": errors,
    "preflight_pass": len(errors) == 0,
}
(OUT / "manifests/preflight.json").write_text(
    json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({k: v for k, v in audit.items()
                  if k not in ("head_dims", "hgb_dims", "feature_columns")},
                 ensure_ascii=False, indent=2))
if errors:
    raise SystemExit(1)

