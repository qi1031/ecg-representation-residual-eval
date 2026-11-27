# -*- coding: utf-8 -*-
"""Phase 4.6 只读统计审计：不训练、不推理、不修改预测。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score  # noqa: E402

R = ROOT / "reports"
OUT = ROOT / "outputs/phase4_5_georgia_cd"
SEEDS = (20251019, 20251020, 20251021)
MODELS = ["A-HGB", "B-HGB", "A+B-HGB", "C-original-ResNet1D", "C-original-TCN",
          "C-only-ResNet1D", "C-only-TCN", "C+A+B-ResNet1D", "C+A+B-TCN"]
PAIRS = [("C-original-ResNet1D", "A+B-HGB"), ("C-original-TCN", "A+B-HGB"),
         ("C-only-ResNet1D", "A+B-HGB"), ("C-only-TCN", "A+B-HGB"),
         ("C+A+B-ResNet1D", "C-only-ResNet1D"), ("C+A+B-TCN", "C-only-TCN"),
         ("C-original-ResNet1D", "C-original-TCN")]


def met(y, p, thr):
    pred = (p >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    return {"auroc": float(roc_auc_score(y, p)),
            "auprc": float(average_precision_score(y, p)),
            "sensitivity": tp / (tp + fn) if tp + fn else float("nan"),
            "specificity": tn / (tn + fp) if tn + fp else float("nan"),
            "brier": float(brier_score_loss(y, p))}


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * p[idx])
        running = max(running, val)
        adj[idx] = running
    return adj


def main() -> int:
    lst = pd.read_csv(OUT / "manifests/final_test_list.csv", encoding="utf-8-sig")
    ids = lst.record_id.astype(str).to_numpy()
    y = lst.CD_label.to_numpy().astype(int)
    n = len(y)
    long = pd.read_parquet(OUT / "predictions/georgia_cd_predictions_long.parquet")
    summary = pd.read_csv(R / "phase4_5B_georgia_metric_summary.csv", encoding="utf-8-sig")
    paircsv = pd.read_csv(R / "phase4_5B_georgia_pairwise_comparison.csv", encoding="utf-8-sig")
    inv = pd.read_csv(R / "phase4_5B_georgia_model_inventory.csv", encoding="utf-8-sig")
    meta = pd.read_csv(OUT / "preprocessed/feature_meta_georgia.csv", encoding="utf-8-sig")

    checks = {"n_records": n, "n_pos": int(y.sum()), "n_neg": int((1 - y).sum()),
              "n_long_rows": len(long), "n_models": int(long.model_name.nunique()),
              "n_seeds": int(long.seed.nunique()),
              "n_model_seed": int(long.groupby(["model_name", "seed"]).ngroups),
              "n_dups": int(long.duplicated(["record_id", "model_name", "seed"]).sum()),
              "all_ids": bool(set(long.record_id) == set(ids)),
              "all_finite": bool(np.isfinite(long.predicted_probability).all()),
              "range_ok": bool(long.predicted_probability.between(0, 1).all())}
    for m in MODELS:
        for s in SEEDS:
            z = long[(long.model_name == m) & (long.seed == s)]
            assert len(z) == n and z.record_id.nunique() == n

    p, thr = {}, {}
    for m in MODELS:
        for s in SEEDS:
            z = long[(long.model_name == m) & (long.seed == s)].set_index("record_id")
            p[(m, s)] = z.loc[ids, "predicted_probability"].to_numpy(float)
            thr[(m, s)] = float(z.frozen_threshold.iloc[0])
    p_avg = {m: np.mean([p[(m, s)] for s in SEEDS], axis=0) for m in MODELS}
    thr_avg = {m: float(np.mean([thr[(m, s)] for s in SEEDS])) for m in MODELS}

    rec_rows = []
    for m in MODELS:
        for s in SEEDS:
            mm = met(y, p[(m, s)], thr[(m, s)])
            rec_rows.append({"model_name": m, "aggregation": "per_seed", "seed": s,
                             "threshold": thr[(m, s)], **mm})
        vals = [met(y, p[(m, s)], thr[(m, s)]) for s in SEEDS]
        rec_rows.append({"model_name": m, "aggregation": "per_seed_mean", "seed": -1,
                         "threshold": float(np.mean([thr[(m, s)] for s in SEEDS])),
                         **{k: float(np.mean([v[k] for v in vals])) for k in vals[0]}})
        rec_rows.append({"model_name": m, "aggregation": "seed_averaged", "seed": -1,
                         "threshold": thr_avg[m], **met(y, p_avg[m], thr_avg[m])})
    rec = pd.DataFrame(rec_rows)
    rec.to_csv(R / "phase4_6_recomputed_metrics.csv", index=False, encoding="utf-8-sig")

    cmp_rows = []
    for _, r in summary.iterrows():
        z = rec[(rec.model_name == r.model_name) &
                (rec.aggregation == r.aggregation) &
                (rec.seed == r.seed)]
        if len(z) != 1:
            continue
        z = z.iloc[0]
        for k in ("auroc", "auprc", "sensitivity", "specificity", "brier"):
            cmp_rows.append({"model_name": r.model_name, "aggregation": r.aggregation,
                             "seed": r.seed, "metric": k,
                             "summary": float(r["sensitivity_at_frozen_threshold" if k == "sensitivity" else k]),
                             "recomputed": float(z[k]),
                             "abs_diff": abs(float(r["sensitivity_at_frozen_threshold" if k == "sensitivity" else k]) - float(z[k]))})
    cmp = pd.DataFrame(cmp_rows)
    cmp.to_csv(R / "phase4_6_metric_recompute_check.csv", index=False, encoding="utf-8-sig")

    # Seed variability: all three pairwise absolute differences
    seed_rows = []
    for m in MODELS:
        diffs = []
        cors = []
        for a in range(3):
            for b in range(a + 1, 3):
                d = np.abs(p[(m, SEEDS[a])] - p[(m, SEEDS[b])])
                diffs.append(d)
                cors.append(float(np.corrcoef(p[(m, SEEDS[a])], p[(m, SEEDS[b])])[0, 1]))
        d = np.concatenate(diffs)
        ps = [met(y, p[(m, s)], thr[(m, s)]) for s in SEEDS]
        seed_rows.append({
            "model_name": m, "seed_max_abs_diff": float(d.max()),
            "seed_median_abs_diff": float(np.median(d)),
            "seed_p95_abs_diff": float(np.percentile(d, 95)),
            "seed_p99_abs_diff": float(np.percentile(d, 99)),
            "seed_min_corr": float(np.min(cors)),
            "seed_median_corr": float(np.median(cors)),
            "per_seed_mean_auroc": float(np.mean([x["auroc"] for x in ps])),
            "seed_averaged_auroc": float(met(y, p_avg[m], thr_avg[m])["auroc"]),
            "ensemble_gain_auroc": float(met(y, p_avg[m], thr_avg[m])["auroc"] -
                                         np.mean([x["auroc"] for x in ps])),
            "per_seed_mean_brier": float(np.mean([x["brier"] for x in ps])),
            "seed_averaged_brier": float(met(y, p_avg[m], thr_avg[m])["brier"]),
            "per_seed_auroc": ";".join(f"{x['auroc']:.6f}" for x in ps),
            "per_seed_brier": ";".join(f"{x['brier']:.6f}" for x in ps),
        })
    seed = pd.DataFrame(seed_rows)
    seed.to_csv(R / "phase4_6_seed_variability.csv", index=False, encoding="utf-8-sig")

    # Pairwise recomputation and Holm
    pair_rows = []
    for first, second in PAIRS:
        a = met(y, p_avg[first], thr_avg[first])
        b = met(y, p_avg[second], thr_avg[second])
        old = paircsv[(paircsv["first"] == first) & (paircsv["second"] == second) &
                      (paircsv.metric == "auroc")].iloc[0]
        pair_rows.append({"comparison": f"{first} minus {second}", "first": first,
                          "second": second, "delta_auroc": a["auroc"] - b["auroc"],
                          "csv_delta_auroc": float(old.delta),
                          "diff": abs((a["auroc"] - b["auroc"]) - float(old.delta)),
                          "p_unadjusted": float(old.p_value),
                          "ci_low": float(old.ci_low), "ci_high": float(old.ci_high)})
    pair = pd.DataFrame(pair_rows)
    # two pre-specified families
    deep = pair[pair.second == "A+B-HGB"].copy()
    deep["p_holm"] = holm(deep.p_unadjusted.values)
    resid = pair[pair.second.isin(["C-only-ResNet1D", "C-only-TCN"])].copy()
    resid["p_holm"] = holm(resid.p_unadjusted.values)
    pair["p_holm"] = np.nan
    pair.loc[deep.index, "p_holm"] = deep["p_holm"]
    pair.loc[resid.index, "p_holm"] = resid["p_holm"]
    pair.to_csv(R / "phase4_6_pairwise_holm.csv", index=False, encoding="utf-8-sig")

    # Cross-database comparison from saved fold-10 predictions
    f10 = pd.read_csv(ROOT / "outputs/phase3_final_test/predictions/fold10_predictions.csv",
                      encoding="utf-8-sig")
    f10 = f10[f10.task == "CD"].copy()
    fp = f10.pivot_table(index=["ecg_id", "y"], columns=["model", "seed"], values="prob")
    ft = f10.groupby(["model", "seed"]).threshold.first()
    yy = fp.index.get_level_values("y").to_numpy(int)
    key = {"A-HGB": "A-hgb", "B-HGB": "B-hgb", "A+B-HGB": "A+B-hgb",
           "C-original-ResNet1D": "C-original-resnet", "C-original-TCN": "C-original-tcn",
           "C-only-ResNet1D": "C-only-resnet", "C-only-TCN": "C-only-tcn",
           "C+A+B-ResNet1D": "C+A+B-resnet", "C+A+B-TCN": "C+A+B-tcn"}
    cross = []
    for m in MODELS:
        ps = [fp[(key[m], s)].to_numpy(float) for s in SEEDS]
        pp = np.mean(ps, axis=0)
        tt = float(np.mean([ft.loc[(key[m], s)] for s in SEEDS]))
        fm = met(yy, pp, tt)
        gm = met(y, p_avg[m], thr_avg[m])
        cross.append({"model_name": m, "fold10_n": len(yy), "fold10_pos": int(yy.sum()),
                      "fold10_prevalence": float(yy.mean()), "fold10_threshold": tt,
                      "georgia_n": n, "georgia_pos": int(y.sum()),
                      "georgia_prevalence": float(y.mean()), "georgia_threshold": thr_avg[m],
                      **{f"fold10_{k}": v for k, v in fm.items()},
                      **{f"georgia_{k}": v for k, v in gm.items()},
                      **{f"delta_{k}": gm[k] - fm[k] for k in fm}})
    crossdf = pd.DataFrame(cross)
    crossdf.to_csv(R / "phase4_6_cross_database.csv", index=False, encoding="utf-8-sig")

    # Assets / A-feature counts
    asset = pd.read_csv(R / "phase4_5A1_frozen_asset_sha256.csv", encoding="utf-8-sig")
    q = long.groupby(["model_name", "seed"]).agg(
        n=("record_id", "size"), h=("checkpoint_sha256", "first"),
        thr=("frozen_threshold", "first")).reset_index()
    qm = q.merge(inv, on=["model_name", "seed"], how="left")
    assets = {"n_inventory": len(inv), "n_predictions": len(q),
              "hash_match": bool((qm.h == qm.sha256).all()),
              "threshold_max_abs_diff": float((qm.thr - qm.threshold).abs().max()),
              "n_cd_asset_rows": int((asset.task == "CD").sum())}
    af = {"ok_A": int(meta.ok_A.sum()), "ok_B": int(meta.ok_B.sum()),
          "fail_A": int((meta.ok_A == 0).sum()), "fail_B": int((meta.ok_B == 0).sum()),
          "reason_counts": meta[meta.ok_A == 0].fail_reason.value_counts().to_dict(),
          "deleted": 0}

    audit = {"coverage": checks, "metric_max_abs_diff": float(cmp.abs_diff.max()),
             "seed": seed.to_dict(orient="records"), "pairwise": pair.to_dict(orient="records"),
             "assets": assets, "features": af}
    (R / "phase4_6_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2),
                                            encoding="utf-8")
    print(json.dumps({"coverage": checks, "metric_max_abs_diff": audit["metric_max_abs_diff"],
                      "assets": assets, "features": af}, ensure_ascii=False, indent=2))
    print(seed[["model_name", "seed_max_abs_diff", "seed_median_corr",
                "per_seed_mean_auroc", "seed_averaged_auroc", "ensemble_gain_auroc"]]
          .to_string(index=False))
    print(pair[["comparison", "delta_auroc", "diff", "p_unadjusted", "p_holm"]]
          .to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())