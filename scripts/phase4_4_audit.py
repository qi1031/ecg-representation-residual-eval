# -*- coding: utf-8 -*-
"""Phase 4.4 只读审计：no_diag 分层、双聚合口径、冻结骨干样本范围。

约束：不训练、不推理、不修改任何历史 CSV；仅读取既有预测/索引/日志。
输出统一写入 reports/phase4_4_*.csv / .json。
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from src.ecgbase.config import load_project_config  # noqa: E402

cfg = load_project_config()
R = ROOT / "reports"
P1 = ROOT / "outputs/phase1_mve/predictions/oof_predictions.csv"
P2 = ROOT / "outputs/phase2_c/predictions/oof_predictions_c.csv"
P22 = ROOT / "outputs/phase2_dprime/predictions/oof_predictions.csv"
P3 = ROOT / "outputs/phase3_final_test/predictions/fold10_predictions.csv"
EMB = ROOT / "outputs/phase2_dprime/embeddings"
SEEDS = (20251019, 20251020, 20251021)
N_BOOT = 1000
BOOT_SEED = 20251019

labels = pd.read_parquet(cfg.data_root / "labels.parquet")
pred3 = pd.read_csv(P3)


def auroc(y, p) -> float:
    y = np.asarray(y).astype(int)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, p))


def ensemble_frame(df: pd.DataFrame, model: str) -> pd.DataFrame:
    d = df[(df.model == model) & df.seed.isin(SEEDS)].copy()
    return (d.groupby("ecg_id")
             .agg(y=("y", "first"), patient_id=("patient_id", "first"),
                  prob=("prob", "mean"), threshold=("threshold", "mean"))
             .reset_index())


def cluster_boot_auroc(frame: pd.DataFrame, n_boot: int = N_BOOT,
                       seed: int = BOOT_SEED) -> dict:
    """患者级 cluster bootstrap；同一重采样下所有模型共用同一批患者（配对）。"""
    y = frame.y.to_numpy().astype(int)
    g = frame.patient_id.to_numpy()
    models = [c for c in frame.columns if c.startswith("p_")]
    uniq = np.unique(g)
    idx_by_group = {pid: np.where(g == pid)[0] for pid in uniq}
    rng = np.random.default_rng(seed)
    store = {m: [] for m in models}
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by_group[pid] for pid in pick])
        yy = y[idx]
        if len(np.unique(yy)) < 2:
            continue
        for m in models:
            v = auroc(yy, frame[m].to_numpy()[idx])
            if np.isfinite(v):
                store[m].append(v)
    return {m[2:]: {"values": np.asarray(v), "auroc": auroc(y, frame[m].to_numpy())}
            for m, v in store.items()}


def pct_rank_median_in_other_neg(no_diag_p: np.ndarray, other_neg_p: np.ndarray) -> float:
    med = float(np.median(no_diag_p))
    return float(100.0 * np.mean(other_neg_p < med))


# 40 条 no_diag
no_diag_ids = labels.index[(labels.has_diagnostic == 0) & (labels.is_test10 == 1)].to_numpy()
assert len(no_diag_ids) == 40
db = pd.read_csv("data/raw/ptb-xl/ptbxl_database.csv", index_col="ecg_id")
codes = db.loc[no_diag_ids, "scp_codes"].apply(ast.literal_eval)
pace_ids = set(codes.index[codes.apply(lambda d: "PACE" in d)])
assert len(pace_ids) == 27, len(pace_ids)

MODELS = sorted(pred3.model.unique())
no_diag_rows, strata_rows = [], []

for task in ("MI", "CD"):
    d3 = pred3[pred3.task == task]
    ens = {m: ensemble_frame(d3, m) for m in MODELS}
    frames = []
    for m in MODELS:
        f = ens[m].rename(columns={"prob": f"p_{m}"})
        frames.append(f[["ecg_id", "y", "patient_id", f"p_{m}"]])
    allf = frames[0]
    for f in frames[1:]:
        allf = allf.merge(f.drop(columns=["y", "patient_id"]), on="ecg_id")
    allf["is_no_diag"] = allf.ecg_id.isin(no_diag_ids)
    pos = allf[allf.y == 1]
    nd = allf[allf.is_no_diag]
    frame = pd.concat([pos, nd], ignore_index=True)
    boot = cluster_boot_auroc(frame)
    other_neg = allf[(allf.y == 0) & (~allf.is_no_diag)]
    for m in MODELS:
        v = boot[m]["values"]
        thr_mean = float(ens[m].set_index("ecg_id").loc[no_diag_ids, "threshold"].mean())
        p_nd = nd[f"p_{m}"].to_numpy()
        per_seed_frac = []
        for s in SEEDS:
            ds = d3[(d3.model == m) & (d3.seed == s)].set_index("ecg_id").loc[no_diag_ids]
            per_seed_frac.append(float((ds.prob >= ds.threshold).mean()))
        no_diag_rows.append({
            "task": task, "model": m,
            "n_pos_records": int(len(pos)), "n_pos_patients": int(pos.patient_id.nunique()),
            "n_no_diag_records": int(len(nd)), "n_no_diag_patients": int(nd.patient_id.nunique()),
            "AUROC_pos_vs_no_diag": round(boot[m]["auroc"], 4),
            "CI_low": round(float(np.percentile(v, 2.5)), 4) if len(v) >= 10 else np.nan,
            "CI_high": round(float(np.percentile(v, 97.5)), 4) if len(v) >= 10 else np.nan,
            "n_boot_valid": int(len(v)),
            "no_diag_median": round(float(np.median(p_nd)), 4),
            "no_diag_IQR_low": round(float(np.percentile(p_nd, 25)), 4),
            "no_diag_IQR_high": round(float(np.percentile(p_nd, 75)), 4),
            "no_diag_median_percentile_in_other_neg":
                round(pct_rank_median_in_other_neg(p_nd, other_neg[f"p_{m}"].to_numpy()), 1),
            "frac_above_threshold_ensemble": round(float((p_nd >= thr_mean).mean()), 3),
            "frac_above_threshold_per_seed_mean": round(float(np.mean(per_seed_frac)), 3),
            "threshold_mean_over_seeds": round(thr_mean, 6),
        })
    for stratum, ids in (("PACE", pace_ids), ("non-PACE", set(no_diag_ids) - pace_ids)):
        sub = allf[allf.ecg_id.isin(ids)]
        fr = pd.concat([pos, sub], ignore_index=True)
        bt = cluster_boot_auroc(fr)
        for m in MODELS:
            v = bt[m]["values"]
            p_s = sub[f"p_{m}"].to_numpy()
            thr_mean = float(ens[m].set_index("ecg_id").loc[list(ids), "threshold"].mean())
            strata_rows.append({
                "task": task, "model": m, "stratum": stratum,
                "n_records": int(len(sub)), "n_patients": int(sub.patient_id.nunique()),
                "n_pos_records": int(len(pos)),
                "AUROC_pos_vs_stratum": round(bt[m]["auroc"], 4),
                "CI_low": round(float(np.percentile(v, 2.5)), 4) if len(v) >= 10 else np.nan,
                "CI_high": round(float(np.percentile(v, 97.5)), 4) if len(v) >= 10 else np.nan,
                "n_boot_valid": int(len(v)),
                "median": round(float(np.median(p_s)), 4),
                "IQR_low": round(float(np.percentile(p_s, 25)), 4),
                "IQR_high": round(float(np.percentile(p_s, 75)), 4),
                "frac_above_threshold_ensemble": round(float((p_s >= thr_mean).mean()), 3),
            })

pd.DataFrame(no_diag_rows).to_csv(R / "phase4_4_no_diag_models.csv", index=False,
                                  encoding="utf-8-sig")
pd.DataFrame(strata_rows).to_csv(R / "phase4_4_no_diag_strata.csv", index=False,
                                 encoding="utf-8-sig")
print("no_diag models/strata written", len(no_diag_rows), len(strata_rows))


# ------------------------------------------------- D. 双聚合口径
def agg_two_ways(d: pd.DataFrame) -> tuple[float, float, float, int, int, int]:
    per_seed = [auroc(g.y, g.prob) for _, g in d.groupby("seed")]
    ens = d.groupby("ecg_id").agg(y=("y", "first"), prob=("prob", "mean"))
    return (float(np.mean(per_seed)), float(np.std(per_seed, ddof=1)),
            auroc(ens.y, ens.prob), int(len(ens)), int(ens.y.sum()),
            int(d.drop_duplicates("ecg_id").patient_id.nunique()))


rows = []
# CV: Phase 1 (HGB)
p1 = pd.read_csv(P1)
for task in ("MI", "CD"):
    for grp in ("A", "B", "A+B"):
        d = p1[(p1.task == task) & (p1.model == "hgb") & (p1.group == grp)]
        m, sd, ens, n, npos, npat = agg_two_ways(d)
        rows.append({"stage": "CV", "task": task, "series": f"{grp}-hgb",
                     "per_seed_mean_AUROC": round(m, 4), "per_seed_sd": round(sd, 4),
                     "seed_avg_pred_AUROC": round(ens, 4), "n_records": n,
                     "n_pos": npos, "n_patients": npat,
                     "source": "outputs/phase1_mve/predictions/oof_predictions.csv"})
# CV: C-original
p2 = pd.read_csv(P2)
for task in ("MI", "CD"):
    for arch in ("resnet", "tcn"):
        d = p2[(p2.task == task) & (p2.model == arch)]
        m, sd, ens, n, npos, npat = agg_two_ways(d)
        rows.append({"stage": "CV", "task": task, "series": f"C-original-{arch}",
                     "per_seed_mean_AUROC": round(m, 4), "per_seed_sd": round(sd, 4),
                     "seed_avg_pred_AUROC": round(ens, 4), "n_records": n,
                     "n_pos": npos, "n_patients": npat,
                     "source": "outputs/phase2_c/predictions/oof_predictions_c.csv"})
# CV: C-only / C+A+B
p22 = pd.read_csv(P22)
for task in ("MI", "CD"):
    for arch in ("resnet", "tcn"):
        for grp in ("C-only", "C+A", "C+B", "C+A+B"):
            d = p22[(p22.task == task) & (p22.arch == arch) & (p22.group == grp)]
            m, sd, ens, n, npos, npat = agg_two_ways(d)
            rows.append({"stage": "CV", "task": task, "series": f"{grp}-{arch}",
                         "per_seed_mean_AUROC": round(m, 4), "per_seed_sd": round(sd, 4),
                         "seed_avg_pred_AUROC": round(ens, 4), "n_records": n,
                         "n_pos": npos, "n_patients": npat,
                         "source": "outputs/phase2_dprime/predictions/oof_predictions.csv"})
# fold 10: all nine models
for task in ("MI", "CD"):
    for model in MODELS:
        d = pred3[(pred3.task == task) & (pred3.model == model)]
        m, sd, ens, n, npos, npat = agg_two_ways(d)
        rows.append({"stage": "fold10", "task": task, "series": model,
                     "per_seed_mean_AUROC": round(m, 4), "per_seed_sd": round(sd, 4),
                     "seed_avg_pred_AUROC": round(ens, 4), "n_records": n,
                     "n_pos": npos, "n_patients": npat,
                     "source": "outputs/phase3_final_test/predictions/fold10_predictions.csv"})
agg = pd.DataFrame(rows)
agg.to_csv(R / "phase4_4_aggregation.csv", index=False, encoding="utf-8-sig")

# Table 8 形态（MI 主文 / CD 附录）
t8 = []
for task in ("MI", "CD"):
    for series in ["A-hgb", "B-hgb", "A+B-hgb", "C-original-resnet", "C-original-tcn",
                   "C-only-resnet", "C-only-tcn", "C+A+B-resnet", "C+A+B-tcn"]:
        cv = agg[(agg.stage == "CV") & (agg.task == task) & (agg.series == series)]
        f10 = agg[(agg.stage == "fold10") & (agg.task == task) & (agg.series == series)]
        t8.append({"task": task, "model": series,
                   "CV_per_seed_mean": cv.per_seed_mean_AUROC.iloc[0],
                   "CV_seed_avg_pred": cv.seed_avg_pred_AUROC.iloc[0],
                   "fold10_per_seed_mean": f10.per_seed_mean_AUROC.iloc[0],
                   "fold10_seed_avg_pred": f10.seed_avg_pred_AUROC.iloc[0],
                   "diff_per_seed_mean": round(f10.per_seed_mean_AUROC.iloc[0]
                                               - cv.per_seed_mean_AUROC.iloc[0], 4),
                   "diff_seed_avg_pred": round(f10.seed_avg_pred_AUROC.iloc[0]
                                               - cv.seed_avg_pred_AUROC.iloc[0], 4),
                   "aggregation_effect_CV": round(cv.seed_avg_pred_AUROC.iloc[0]
                                                   - cv.per_seed_mean_AUROC.iloc[0], 4),
                   "aggregation_effect_fold10": round(f10.seed_avg_pred_AUROC.iloc[0]
                                                       - f10.per_seed_mean_AUROC.iloc[0], 4)})
pd.DataFrame(t8).to_csv(R / "phase4_4_table8_dual.csv", index=False, encoding="utf-8-sig")
print("aggregation written")


# ------------------------------------------------- D4. HGB seed 处理
hgb_rows = []
for task in ("MI", "CD"):
    for model in ("A-hgb", "B-hgb", "A+B-hgb"):
        d = pred3[(pred3.task == task) & (pred3.model == model)]
        piv = d.pivot_table(index="ecg_id", columns="seed", values="prob")
        arr = piv[list(SEEDS)].to_numpy()
        max_diff = float(np.max(np.abs(arr - arr[:, [0]])))
        hgb_rows.append({"task": task, "model": model, "n_seeds_saved": int(piv.shape[1]),
                         "max_abs_prob_diff_vs_seed1": max_diff,
                         "identical_across_seeds": bool(max_diff < 1e-12),
                         "per_seed_AUROC": ";".join(
                             f"{s}:{auroc(d[d.seed == s].y, d[d.seed == s].prob):.4f}" for s in SEEDS)})
# CV 侧也核对（注意 CV 每个 seed 的折划分不同，预测不同属预期）
p1h = p1[p1.model == "hgb"]
for task in ("MI", "CD"):
    for grp in ("A", "B", "A+B"):
        d = p1h[(p1h.task == task) & (p1h.group == grp)]
        hgb_rows.append({"task": task, "model": f"CV-{grp}-hgb", "n_seeds_saved": 3,
                         "max_abs_prob_diff_vs_seed1": float("nan"),
                         "identical_across_seeds": False,
                         "per_seed_AUROC": ";".join(
                             f"{s}:{auroc(d[d.seed == s].y, d[d.seed == s].prob):.4f}" for s in SEEDS)})
pd.DataFrame(hgb_rows).to_csv(R / "phase4_4_hgb_seed_check.csv", index=False,
                              encoding="utf-8-sig")


# ------------------------------------------------- A2. 残余比较全量
res_rows = []
ds22 = pd.read_csv(ROOT / "outputs/phase2_dprime/metrics/delta_summary.csv")
for task in ("MI", "CD"):
    for arch in ("resnet", "tcn"):
        for cmp_, ref in (("C+A - C-only", "C-only"), ("C+B - C-only", "C-only"),
                          ("C+A+B - C-only", "C-only")):
            r = ds22[(ds22.task == task) & (ds22.arch == arch) & (ds22.comparison == cmp_)]
            if r.empty:
                continue
            r = r.iloc[0]
            point = (agg[(agg.stage == "CV") & (agg.task == task)
                         & (agg.series == cmp_.split(" - ")[0] + f"-{arch}")].seed_avg_pred_AUROC.iloc[0]
                     - agg[(agg.stage == "CV") & (agg.task == task)
                           & (agg.series == ref + f"-{arch}")].seed_avg_pred_AUROC.iloc[0])
            res_rows.append({"stage": "CV", "task": task, "arch": arch, "comparison": cmp_,
                             "point_delta": round(float(point), 4),
                             "boot_mean_delta": round(float(r.auroc_delta), 4),
                             "CI_low": round(float(r.auroc_ci_low), 4),
                             "CI_high": round(float(r.auroc_ci_high), 4),
                             "p": r.auroc_p_str,
                             "source": "outputs/phase2_dprime/metrics/delta_summary.csv"})
d3d = pd.read_csv(ROOT / "outputs/phase3_final_test/metrics/fold10_deltas.csv")
for task in ("MI", "CD"):
    for cmp_ in ("C+A+B-resnet - C-only-resnet", "C+A+B-tcn - C-only-tcn"):
        r = d3d[(d3d.task == task) & (d3d.comparison == cmp_) & (d3d.metric == "auroc")].iloc[0]
        res_rows.append({"stage": "fold10", "task": task, "arch": cmp_.split("-")[-1],
                         "comparison": cmp_, "point_delta": round(float(r.delta), 4),
                         "boot_mean_delta": round(float(r.delta), 4),
                         "CI_low": round(float(r.ci_low), 4),
                         "CI_high": round(float(r.ci_high), 4),
                         "p": r.p_str,
                         "source": "outputs/phase3_final_test/metrics/fold10_deltas.csv"})
res = pd.DataFrame(res_rows)
res.to_csv(R / "phase4_4_residual_all.csv", index=False, encoding="utf-8-sig")
pos_max = res[res.comparison.str.contains("C\\+A\\+B")]["point_delta"].max()
print("max C+A+B-C-only point delta:", pos_max)


# ------------------------------------------------- C. 冻结骨干样本审计
headlog = pd.read_csv(ROOT / "outputs/phase2_dprime/metrics/head_run_log.csv")
emb_rows = []
for f in sorted(EMB.glob("*_b.npz")):
    zb = np.load(f)
    za = np.load(f.with_name(f.name.replace("_b.npz", "_a.npz")))
    itr, iva = za["inner_tr_idx"], za["inner_va_idx"]
    tr, va = zb["tr_idx"], zb["va_idx"]
    tag = f.name.replace("_b.npz", "")
    task, seed, fold, arch = tag.split("_")
    emb_rows.append({
        "file": f.name, "task": task, "seed": int(seed), "fold": int(fold), "arch": arch,
        "n_inner_tr": len(itr), "n_inner_va": len(iva), "n_tr": len(tr), "n_va": len(va),
        "inner_tr_inner_va_overlap": int(len(np.intersect1d(itr, iva))),
        "inner_tr_plus_inner_va_eq_tr": bool(set(itr) | set(iva) == set(tr)),
        "inner_tr_in_outer_va": int(len(np.intersect1d(itr, va))),
        "inner_va_in_outer_va": int(len(np.intersect1d(iva, va))),
        "tr_va_overlap": int(len(np.intersect1d(tr, va))),
        "backbone_a_training_records": int(len(itr)),
        "backbone_b_training_records": int(len(tr)),
        "head_selection_train_records": int(len(itr)),
        "head_selection_earlystop_records": int(len(iva)),
        "final_head_training_records": int(len(tr)),
        "outer_test_records": int(len(va)),
    })
emb_chk = pd.DataFrame(emb_rows)
emb_chk.to_csv(R / "phase4_4_embedding_index_audit.csv", index=False, encoding="utf-8-sig")

# 外层测试折 AUROC（OOF 预测），与 head_run_log 的 inner_va AUROC 对齐
folds_map = {}
for task in ("MI", "CD"):
    for seed in SEEDS:
        fr = pd.read_csv(cfg.data_root / f"folds_{task}_seed{seed}.csv", index_col=0)
        folds_map[(task, seed)] = fr["cv_fold"].astype(int)
oof = pd.read_csv(P22)
run_rows = []
for (task, seed, arch, group), d in oof.groupby(["task", "seed", "arch", "group"]):
    fm = folds_map[(task, seed)]
    for fold, g in d.groupby(d.ecg_id.map(fm)):
        hl = headlog[(headlog.task == task) & (headlog.seed == seed) & (headlog.fold == fold)
                     & (headlog.arch == arch) & (headlog.group == group)]
        run_rows.append({
            "task": task, "seed": int(seed), "fold": int(fold), "arch": arch, "group": group,
            "n_outer_va": int(len(g)),
            "outer_va_AUROC": round(auroc(g.y, g.prob), 4),
            "inner_va_AUROC_saved": round(float(hl.head_inner_auroc.iloc[0]), 4) if len(hl) else np.nan,
            "gap_inner_va_minus_outer_va":
                round(float(hl.head_inner_auroc.iloc[0]) - auroc(g.y, g.prob), 4) if len(hl) else np.nan,
            "inner_tr_AUROC": "not saved",
            "source": "oof_predictions.csv + head_run_log.csv",
        })
run = pd.DataFrame(run_rows)
run.to_csv(R / "phase4_4_embedding_auroc.csv", index=False, encoding="utf-8-sig")

# 聚合：每 task/arch/group 的 seed 平均
summary = (run.groupby(["task", "arch", "group"])
           .agg(inner_va_mean=("inner_va_AUROC_saved", "mean"),
                outer_va_mean=("outer_va_AUROC", "mean"),
                gap_mean=("gap_inner_va_minus_outer_va", "mean"),
                gap_min=("gap_inner_va_minus_outer_va", "min"),
                gap_max=("gap_inner_va_minus_outer_va", "max"))
           .round(4).reset_index())
summary.to_csv(R / "phase4_4_embedding_auroc_summary.csv", index=False, encoding="utf-8-sig")
print("embedding audit written; max gap:", float(run.gap_inner_va_minus_outer_va.max()))



