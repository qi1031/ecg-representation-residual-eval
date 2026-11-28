# -*- coding: utf-8 -*-
"""Phase 5A: Linear representation probing of frozen deep ECG embeddings.

For each (task, arch, seed, outer fold) in the Phase 2 D' CV protocol (60 folds total):
- Fits a RidgeCV linear probe from standardized frozen deep embeddings (ResNet1D 256-d,
  TCN 64-d) to each of the 34 handcrafted morphological features (A) and 24 spectral/
  wavelet features (B).
- Target winsorization (0.1%--99.9%) and standardization are fitted strictly on valid
  (non-NaN) outer-training observations; evaluation is performed on valid outer-validation
  observations from strictly disjoint patients (zero leakage, no target imputation).
- Computes pooled out-of-fold R^2, Pearson r, and Spearman rho per seed, aggregates across
  the 3 seeds, and tests Spearman correlation between each feature's diagnostic relevance
  (univariate AUROC for MI / CD) and its linear decodability (R^2) in the deep embedding.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from scipy.stats import pearsonr, spearmanr  # noqa: E402
from sklearn.linear_model import RidgeCV  # noqa: E402
from sklearn.metrics import r2_score, roc_auc_score  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from src.ecgbase.config import dump_json, load_project_config  # noqa: E402

# Clinical sub-groupings for Table / Figure reporting
FEATURE_SUBGROUPS = {
    # Rhythm & intervals (8)
    "hr_bpm": "Rhythm & intervals",
    "rr_mean_ms": "Rhythm & intervals",
    "rr_sd_ms": "Rhythm & intervals",
    "rr_rmssd_ms": "Rhythm & intervals",
    "qrs_dur_ms": "Rhythm & intervals",
    "qt_ms": "Rhythm & intervals",
    "qtc_bazett_ms": "Rhythm & intervals",
    "pr_ms": "Rhythm & intervals",
    # Axes & voltage criteria (4)
    "qrs_axis_deg": "Axes & voltage",
    "t_axis_deg": "Axes & voltage",
    "sokolow_lyon_mv": "Axes & voltage",
    "cornell_mv": "Axes & voltage",
    # ST / T repolarization (6)
    "st_max_abs_mv": "ST/T repolarization",
    "st_elev_leads": "ST/T repolarization",
    "st_dep_leads": "ST/T repolarization",
    "t_amp_max_abs_mv": "ST/T repolarization",
    "t_inv_leads": "ST/T repolarization",
    "tpeak_tend_ms": "ST/T repolarization",
    # Multi-lead amplitude/area stats (6)
    "lead_std_mean_mv": "Global morphology",
    "lead_std_max_mv": "Global morphology",
    "r_amp_max_mv": "Global morphology",
    "s_amp_min_mv": "Global morphology",
    "qrs_amp_range_mv": "Global morphology",
    "qrs_area_mean_mv": "Global morphology",
    # Lead-specific Q/R/S/T/ST (10)
    "r_v5_mv": "Lead-specific amp/ST",
    "s_v1_mv": "Lead-specific amp/ST",
    "r_avl_mv": "Lead-specific amp/ST",
    "q_iii_mv": "Lead-specific amp/ST",
    "q_avf_mv": "Lead-specific amp/ST",
    "t_ii_mv": "Lead-specific amp/ST",
    "t_v2_mv": "Lead-specific amp/ST",
    "t_v5_mv": "Lead-specific amp/ST",
    "st_v2_mv": "Lead-specific amp/ST",
    "st_v5_mv": "Lead-specific amp/ST",
}


def get_subgroup(feat: str, family: str) -> str:
    if family == "A":
        return FEATURE_SUBGROUPS.get(feat, "Other A")
    if feat in ("bp_8_15_v1v3_rel", "bp_8_15_v5v6_rel", "bp_8_15_ratio_v5v6_v1v3"):
        return "Spatial spectral contrast"
    if feat.startswith("bp_") or feat in ("spectral_entropy", "dominant_freq_hz", "band_ratio_low_high"):
        return "Welch spectral"
    return "Wavelet sub-band"


def main() -> int:
    t0 = time.time()
    cfg = load_project_config()
    exp = yaml.safe_load((ROOT / "configs" / "phase2.yaml").read_text(encoding="utf-8"))
    EMB = ROOT / "outputs" / "phase2_dprime" / "embeddings"
    OUT = ROOT / "outputs" / "phase5_supplementary" / "probing"
    OUT.mkdir(parents=True, exist_ok=True)

    A = pd.read_parquet(cfg.data_root / "features_A.parquet")
    B = pd.read_parquet(cfg.data_root / "features_B.parquet")
    labels = pd.read_parquet(cfg.data_root / "labels.parquet")
    F = pd.concat([A, B], axis=1)
    a_cols = list(A.columns)
    b_cols = list(B.columns)
    all_cols = a_cols + b_cols
    fam_map = {c: "A" for c in a_cols} | {c: "B" for c in b_cols}

    # Univariate diagnostic AUROC on the 17,084-record CV pool (folds 1-8 analyzable)
    cv_pool = labels[(labels["strat_fold"] <= 8) & (labels["has_diagnostic"] == 1)]
    cv_ids = cv_pool.index
    univ_auc = {}
    for task in exp["labels"]:
        y_task = cv_pool[task].to_numpy().astype(int)
        for col in all_cols:
            v = F.loc[cv_ids, col].to_numpy(dtype=np.float64)
            m = np.isfinite(v)
            auc = roc_auc_score(y_task[m], v[m])
            univ_auc[(task, col)] = float(max(auc, 1.0 - auc))

    alphas = np.logspace(-1, 5, 13)
    per_seed_rows = []

    for task in exp["labels"]:
        for arch in ("resnet", "tcn"):
            for seed in exp["seeds"]:
                folds_df = pd.read_csv(cfg.data_root / f"folds_{task}_seed{seed}.csv", index_col=0)
                pat_map = folds_df["patient_id"]
                # Accumulate pooled OOF predictions per feature
                oof_true = {c: [] for c in all_cols}
                oof_pred = {c: [] for c in all_cols}
                oof_n = {c: 0 for c in all_cols}

                for k in range(5):
                    tag = f"{task}_{seed}_{k}_{arch}"
                    zb = np.load(EMB / f"{tag}_b.npz")
                    tr_emb = zb["tr_emb"].astype(np.float64)
                    va_emb = zb["va_emb"].astype(np.float64)
                    tr_idx = zb["tr_idx"]
                    va_idx = zb["va_idx"]

                    # Verify zero patient overlap
                    assert len(set(pat_map.loc[tr_idx]) & set(pat_map.loc[va_idx])) == 0

                    scaler = StandardScaler()
                    X_tr = scaler.fit_transform(tr_emb)
                    X_va = scaler.transform(va_emb)

                    # Fast SVD-based batched RidgeCV for features with identical valid masks!
                    F_tr_df = F.loc[tr_idx, all_cols]
                    F_va_df = F.loc[va_idx, all_cols]

                    # Group features by exact training valid mask (all 24 B features have 0 NaNs;
                    # many A features share the exact same R-peak valid mask!)
                    mask_groups = {}
                    for col in all_cols:
                        yt = F_tr_df[col].to_numpy(dtype=np.float64)
                        mt = np.isfinite(yt)
                        key = mt.tobytes()
                        mask_groups.setdefault(key, (mt, []))[1].append(col)

                    for key, (mt, cols_in_grp) in mask_groups.items():
                        Xm_tr = X_tr[mt]
                        # Build standardized targets matrix Y_tr (n_valid, n_cols)
                        Y_tr_list = []
                        y_stats = {}
                        for col in cols_in_grp:
                            yt = F_tr_df[col].to_numpy(dtype=np.float64)[mt]
                            lo, hi = np.quantile(yt, [0.001, 0.999])
                            yt_c = np.clip(yt, lo, hi)
                            mu = float(yt_c.mean())
                            sd = float(yt_c.std())
                            sd = sd if sd > 1e-12 else 1.0
                            y_stats[col] = (lo, hi, mu, sd)
                            Y_tr_list.append((yt_c - mu) / sd)
                        Y_tr_mat = np.column_stack(Y_tr_list)

                        # Multi-output RidgeCV with per-target optimal alpha!
                        probe = RidgeCV(alphas=alphas, alpha_per_target=True)
                        probe.fit(Xm_tr, Y_tr_mat)
                        Y_va_hat_all = probe.predict(X_va)
                        if Y_va_hat_all.ndim == 1:
                            Y_va_hat_all = Y_va_hat_all[:, None]

                        for j, col in enumerate(cols_in_grp):
                            yv = F_va_df[col].to_numpy(dtype=np.float64)
                            mv = np.isfinite(yv)
                            lo, hi, mu, sd = y_stats[col]
                            yv_std = (np.clip(yv[mv], lo, hi) - mu) / sd
                            yh = Y_va_hat_all[mv, j]
                            oof_true[col].append(yv_std)
                            oof_pred[col].append(yh)
                            oof_n[col] += int(mv.sum())

                for col in all_cols:
                    yt_all = np.concatenate(oof_true[col])
                    yp_all = np.concatenate(oof_pred[col])
                    r2 = float(r2_score(yt_all, yp_all))
                    pr = float(pearsonr(yt_all, yp_all).statistic)
                    sr = float(spearmanr(yt_all, yp_all).statistic)
                    fam = fam_map[col]
                    per_seed_rows.append({
                        "task": task, "arch": arch, "seed": int(seed),
                        "family": fam, "subgroup": get_subgroup(col, fam),
                        "feature": col, "n_valid": int(oof_n[col]),
                        "r2": r2, "pearson_r": pr, "spearman_rho": sr,
                        "univ_auroc": univ_auc[(task, col)],
                    })
                print(f"[Probe {task} {arch:6s} s={seed}] mean R2 A="
                      f"{np.mean([r['r2'] for r in per_seed_rows[-58:-24]]):.3f}, "
                      f"B={np.mean([r['r2'] for r in per_seed_rows[-24:]]):.3f} "
                      f"({time.time()-t0:.1f}s)", flush=True)

    df_seed = pd.DataFrame(per_seed_rows)
    df_seed.to_csv(OUT / "probing_per_seed.csv", index=False, encoding="utf-8-sig")

    # Aggregate across 3 seeds
    df_agg = (df_seed.groupby(["task", "arch", "family", "subgroup", "feature"], as_index=False)
              .agg(r2_mean=("r2", "mean"), r2_sd=("r2", "std"),
                   pearson_r_mean=("pearson_r", "mean"),
                   spearman_rho_mean=("spearman_rho", "mean"),
                   n_valid=("n_valid", "first"),
                   univ_auroc=("univ_auroc", "first")))
    df_agg.to_csv(OUT / "probing_summary_by_feature.csv", index=False, encoding="utf-8-sig")

    # Family-level & subgroup-level summary
    fam_summary = (df_agg.groupby(["task", "arch", "family"], as_index=False)
                   .agg(n_features=("feature", "count"),
                        r2_mean=("r2_mean", "mean"),
                        r2_median=("r2_mean", "median"),
                        r2_iqr_lo=("r2_mean", lambda x: float(np.percentile(x, 25))),
                        r2_iqr_hi=("r2_mean", lambda x: float(np.percentile(x, 75))),
                        r2_max=("r2_mean", "max"),
                        n_r2_ge_050=("r2_mean", lambda x: int((x >= 0.50).sum())),
                        n_r2_ge_030=("r2_mean", lambda x: int((x >= 0.30).sum())),
                        pearson_median=("pearson_r_mean", "median")))
    fam_summary.to_csv(OUT / "probing_family_summary.csv", index=False, encoding="utf-8-sig")

    sub_summary = (df_agg.groupby(["task", "arch", "family", "subgroup"], as_index=False)
                   .agg(n_features=("feature", "count"),
                        r2_mean=("r2_mean", "mean"),
                        r2_median=("r2_mean", "median"),
                        r2_max=("r2_mean", "max"),
                        pearson_mean=("pearson_r_mean", "mean")))
    sub_summary.to_csv(OUT / "probing_subgroup_summary.csv", index=False, encoding="utf-8-sig")

    # Correlation between univariate diagnostic AUROC and embedding probing R^2
    corr_rows = []
    for task in exp["labels"]:
        for arch in ("resnet", "tcn"):
            for fam_label, mask_fam in [("All (A+B)", ["A", "B"]), ("A (Morphology)", ["A"]), ("B (Spectral)", ["B"])]:
                sub = df_agg[(df_agg.task == task) & (df_agg.arch == arch) & (df_agg.family.isin(mask_fam))]
                res = spearmanr(sub["univ_auroc"], sub["r2_mean"])
                corr_rows.append({
                    "task": task, "arch": arch, "scope": fam_label,
                    "n_features": int(len(sub)),
                    "spearman_rho": float(res.statistic),
                    "p_value": float(res.pvalue),
                })
    df_corr = pd.DataFrame(corr_rows)
    df_corr.to_csv(OUT / "probing_relevance_correlation.csv", index=False, encoding="utf-8-sig")

    # Task-specificity comparison (CD embedding vs MI embedding on ResNet1D)
    piv_r = df_agg[df_agg.arch == "resnet"].pivot(index=["family", "subgroup", "feature"], columns="task", values="r2_mean").reset_index()
    piv_r["CD_minus_MI"] = piv_r["CD"] - piv_r["MI"]
    piv_r.to_csv(OUT / "probing_task_specificity_resnet.csv", index=False, encoding="utf-8-sig")

    print("\n=== FAMILY SUMMARY ===")
    print(fam_summary.round(4).to_string(index=False))
    print("\n=== RELEVANCE CORRELATION (univ AUROC vs probing R2) ===")
    print(df_corr.round(4).to_string(index=False))
    print("\n=== TOP 12 DECODABLE FEATURES (ResNet1D, MI) ===")
    print(df_agg[(df_agg.arch == "resnet") & (df_agg.task == "MI")]
          .sort_values("r2_mean", ascending=False).head(12)[
              ["family", "feature", "r2_mean", "pearson_r_mean", "univ_auroc"]
          ].round(4).to_string(index=False))
    print("\n=== TOP 12 DECODABLE FEATURES (ResNet1D, CD) ===")
    print(df_agg[(df_agg.arch == "resnet") & (df_agg.task == "CD")]
          .sort_values("r2_mean", ascending=False).head(12)[
              ["family", "feature", "r2_mean", "pearson_r_mean", "univ_auroc"]
          ].round(4).to_string(index=False))
    print("\n=== BIGGEST TASK-SPECIFICITY SHIFTS (ResNet1D CD - MI) ===")
    print("Higher in CD:")
    print(piv_r.sort_values("CD_minus_MI", ascending=False).head(6).round(4).to_string(index=False))
    print("Higher in MI:")
    print(piv_r.sort_values("CD_minus_MI", ascending=True).head(6).round(4).to_string(index=False))

    dump_json({
        "elapsed_sec": round(time.time() - t0, 1),
        "n_folds_per_seed": 5, "n_seeds": 3, "n_features": len(all_cols),
        "alphas": [float(a) for a in alphas],
    }, OUT / "probing_manifest.json")
    print(f"\nCompleted probing in {time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
