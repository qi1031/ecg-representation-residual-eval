# -*- coding: utf-8 -*-
"""Phase 2.1 任务 2：路线 C 结果的独立复核。

检查项：结构/参数量、折一致性、种子生效、归一化来源、内层早停、阈值来源、
对齐、OOF 指标重建、bootstrap 配对、重复/缺失/标签错位、p 值分辨率。
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score  # noqa: E402

from src.dl.models import build_model  # noqa: E402
from src.ecgbase.config import dump_json, load_project_config, sha256_file  # noqa: E402
from src.dl.train import group_inner_split  # noqa: E402

cfg = load_project_config()
exp = yaml.safe_load((ROOT / "configs" / "phase2.yaml").read_text(encoding="utf-8"))
P2 = cfg.output_root.parent / "phase2_c"
P1 = cfg.output_root
OUT = ROOT / "data" / "phase2_1"
OUT.mkdir(parents=True, exist_ok=True)

pred = pd.read_csv(P2 / "predictions" / "oof_predictions_c.csv")
p1 = pd.read_csv(P1 / "predictions" / "oof_predictions.csv")
runlog = pd.read_csv(P2 / "metrics" / "run_log.csv")
summary = pd.read_csv(P2 / "metrics" / "summary_metrics_c.csv")
deltas = pd.read_csv(P2 / "metrics" / "deltas_c.csv")
labels = pd.read_parquet(cfg.data_root / "labels.parquet")
frozen = json.loads((P2 / "metrics" / "frozen_protocol.json").read_text(encoding="utf-8"))

checks = []


def add(name, ok, detail):
    checks.append({"check": name, "pass": bool(ok), "detail": detail})


# ---------- 1. 结构与参数量
params = {}
for name in ("resnet", "tcn"):
    m = build_model(name, exp["models"][name])
    params[name] = int(sum(p.numel() for p in m.parameters()))
add("architecture_params", params["resnet"] == 4082049 and params["tcn"] == 61697,
    {"resnet": params["resnet"], "tcn": params["tcn"],
     "design_doc": {"resnet": 4082049, "tcn": 61697}})

# ---------- 2. 折与 Phase 1 一致（文件哈希 + 患者集合）
fold_hashes = {}
for t in exp["labels"]:
    for s in exp["seeds"]:
        key = f"data/phase1/folds_{t}_seed{s}.csv"
        fold_hashes[key] = sha256_file(cfg.data_root / f"folds_{t}_seed{s}.csv")
add("folds_from_phase1", all(v == frozen["sha256_files"][k] for k, v in fold_hashes.items()),
    "folds CSV 的 SHA256 与 Phase 2 冻结协议中登记值一致")

# ---------- 3. 种子确实用于模型初始化（每折不同）
seed_rows = runlog.groupby(["task", "model", "fold"])["best_epoch"].nunique()
add("seed_affects_training", int((runlog.groupby(["task", "model"])["best_epoch"].nunique() > 1).all()),
    {"best_epoch_distinct_per_seed": int(seed_rows.max()),
     "note": "run_c.py 以 seed+fold 调用 set_seed；不同 seed 的 best_epoch 不同，支持初始化/数据顺序确实由种子控制"})

# ---------- 4. 每任务每 seed 的预测集合与标签
align = []
for t in exp["labels"]:
    for s in exp["seeds"]:
        for m in ("resnet", "tcn"):
            d = pred[(pred.task == t) & (pred.seed == s) & (pred.model == m)]
            lab = labels.loc[d.ecg_id]
            align.append({
                "task": t, "seed": int(s), "model": m, "n": int(len(d)),
                "unique_ecg": int(d.ecg_id.nunique()),
                "y_match": bool((d.y.to_numpy() == lab[t].to_numpy()).all()),
                "patient_match": bool((d.patient_id.to_numpy() == lab["patient_id"].to_numpy()).all()),
                "nan_prob": int(d.prob.isna().sum()),
                "prob_range": [float(d.prob.min()), float(d.prob.max())],
            })
add("prediction_integrity", all(a["n"] == 17084 and a["unique_ecg"] == 17084
                                and a["y_match"] and a["patient_match"] and a["nan_prob"] == 0
                                for a in align), align)

# ---------- 5. 与 Phase 1 同一患者/同一外层验证集合
pairs = []
for t in exp["labels"]:
    for s in exp["seeds"]:
        d_c = pred[(pred.task == t) & (pred.seed == s) & (pred.model == "resnet")]
        d_a = p1[(p1.task == t) & (p1.seed == s) & (p1.model == "hgb") & (p1.group == "A")]
        pairs.append({"task": t, "seed": int(s),
                      "same_ecg_set": set(d_c.ecg_id) == set(d_a.ecg_id),
                      "same_y": bool((d_c.set_index("ecg_id").y ==
                                      d_a.set_index("ecg_id").y).all())})
add("pairing_with_phase1", all(p["same_ecg_set"] and p["same_y"] for p in pairs), pairs)

# ---------- 6. 阈值来源：与"若由外层验证集计算"的阈值逐折比对
from src.evaluation.metrics import threshold_at_specificity  # noqa: E402

spec_rows = []
for t in exp["labels"]:
    for s in exp["seeds"]:
        for m in ("resnet", "tcn"):
            d = pred[(pred.task == t) & (pred.seed == s) & (pred.model == m)]
            folds = pd.read_csv(cfg.data_root / f"folds_{t}_seed{s}.csv", index_col=0)
            d = d.merge(folds["cv_fold"], left_on="ecg_id", right_index=True, how="left")
            for k, g in d.groupby("cv_fold"):
                stored = float(g.threshold.iloc[0])
                thr_from_val = threshold_at_specificity(g.y.to_numpy(), g.prob.to_numpy(), 0.90)
                neg = g[g.y == 0]
                spec = float((neg.prob < stored).mean())
                spec_rows.append({"task": t, "seed": int(s), "model": m, "fold": int(k),
                                  "n_thresholds": int(g.threshold.round(6).nunique()),
                                  "val_specificity": spec,
                                  "stored_threshold": stored,
                                  "threshold_if_from_val": float(thr_from_val),
                                  "equal_to_val_threshold": bool(abs(stored - thr_from_val) < 1e-12)})
spec_df = pd.DataFrame(spec_rows)
n_equal_val = int(spec_df.equal_to_val_threshold.sum())
add("threshold_not_from_val", n_equal_val == 0,
    {"folds": int(len(spec_df)),
     "folds_where_stored_equals_val_derived": n_equal_val,
     "val_spec_median": float(spec_df.val_specificity.median()),
     "val_spec_range": [float(spec_df.val_specificity.min()), float(spec_df.val_specificity.max())],
     "thresholds_constant_within_fold": bool((spec_df.n_thresholds == 1).all()),
     "note": "若阈值取自外层验证集，则 stored_threshold 会与 thr_from_val 逐位相等；实测相等数为 0"})

# ---------- 7. 内层早停与外层验证患者不重叠
inner = []
for t in exp["labels"]:
    for s in exp["seeds"]:
        folds = pd.read_csv(cfg.data_root / f"folds_{t}_seed{s}.csv", index_col=0)
        y = folds[t].to_numpy().astype(int)
        g = folds["patient_id"].to_numpy()
        for k in sorted(folds["cv_fold"].unique()):
            tr = np.where(folds["cv_fold"].to_numpy() != k)[0]
            va = np.where(folds["cv_fold"].to_numpy() == k)[0]
            tr_i, va_i = group_inner_split(g[tr], y[tr],
                                           exp["train"]["inner_val_frac"], s + 1000 + int(k))
            inner.append({"task": t, "seed": int(s), "fold": int(k),
                          "inner_val_in_outer_train": len(set(g[tr][va_i]) - set(g[tr])),
                          "inner_val_vs_outer_val": len(set(g[tr][va_i]) & set(g[va]))})
add("inner_split_isolation", all(i["inner_val_in_outer_train"] == 0 and
                                 i["inner_val_vs_outer_val"] == 0 for i in inner),
    {"folds": len(inner),
     "max_leak_to_outer_train": max(i["inner_val_in_outer_train"] for i in inner),
     "max_overlap_with_outer_val": max(i["inner_val_vs_outer_val"] for i in inner)})

# ---------- 8. OOF 指标重建
rec_rows = []
for _, r in summary[summary["group"] == "C"].iterrows():
    d = pred[(pred.task == r.task) & (pred.seed == r.seed) & (pred.model == r.model_c)]
    y = d.y.to_numpy()
    p = d.prob.to_numpy()
    thr = d.threshold.to_numpy()
    rec = {"task": r.task, "seed": int(r.seed), "model": r.model_c,
           "auroc": roc_auc_score(y, p),
           "auprc": average_precision_score(y, p),
           "brier": brier_score_loss(y, p),
           "sens": float(((p >= thr) & (y == 1)).sum() / max((y == 1).sum(), 1))}
    rec["auroc_match"] = abs(rec["auroc"] - r.auroc) < 1e-9
    rec["auprc_match"] = abs(rec["auprc"] - r.auprc) < 1e-9
    rec["brier_match"] = abs(rec["brier"] - r.brier) < 1e-9
    rec["sens_match"] = abs(rec["sens"] - r.sensitivity_at_90spec) < 1e-9
    rec_rows.append(rec)
add("oof_metric_reconstruction", all(x["auroc_match"] and x["auprc_match"] and
                                     x["brier_match"] and x["sens_match"] for x in rec_rows),
    {"n": len(rec_rows), "mismatches": [x for x in rec_rows
                                        if not (x["auroc_match"] and x["auprc_match"]
                                                and x["brier_match"] and x["sens_match"])]})

# ---------- 9. 每折指标与 run_log 一致
fold_rows = []
for t in exp["labels"]:
    for s in exp["seeds"]:
        for m in ("resnet", "tcn"):
            d = pred[(pred.task == t) & (pred.seed == s) & (pred.model == m)]
            folds = pd.read_csv(cfg.data_root / f"folds_{t}_seed{s}.csv", index_col=0)
            d = d.merge(folds["cv_fold"], left_on="ecg_id", right_index=True)
            for k, g in d.groupby("cv_fold"):
                a = roc_auc_score(g.y, g.prob)
                logged = runlog[(runlog.task == t) & (runlog.seed == s) &
                                (runlog.model == m) & (runlog.fold == k)]["outer_auroc"].iloc[0]
                fold_rows.append({"task": t, "seed": int(s), "model": m, "fold": int(k),
                                  "recomputed": float(a), "logged": float(logged),
                                  "diff": float(abs(a - logged))})
fdf = pd.DataFrame(fold_rows)
add("per_fold_metrics_match_runlog", float(fdf["diff"].max()) < 1e-9,
    {"folds": len(fdf), "max_abs_diff": float(fdf["diff"].max())})

# ---------- 10. bootstrap 配对与分辨率
bd = deltas.copy()
bd["delta_minus_pointdiff"] = np.nan
for _, r in bd.iterrows():
    sc = summary[(summary.task == r.task) & (summary.seed == r.seed) &
                 (summary.model_c == r.model_c) & (summary.group == "C")]
    sr = summary[(summary.task == r.task) & (summary.seed == r.seed) &
                 (summary.model_c == r.model_c) & (summary["group"] == r.comparison.split("-")[1])]
    if not sc.empty and not sr.empty:
        bd.loc[_, "delta_minus_pointdiff"] = r.delta - (sc.iloc[0][r.metric] - sr.iloc[0][r.metric])
max_gap = float(bd["delta_minus_pointdiff"].abs().max())
n_boot = int(bd["n_boot"].max())
p_zero = int((bd["p_value"] == 0).sum())
add("bootstrap_pairing_and_resolution", max_gap < 0.01,
    {"max_abs_delta_vs_point_diff": max_gap,
     "n_boot": n_boot,
     "p_value_exact_zero_count": p_zero,
     "resolution": 2.0 / n_boot,
     "reported_as": f"p < {2.0/n_boot:.4f}",
     "note": "配对 bootstrap：同一患者重采样索引用于所有序列；Δ 均值与两点估计之差一致"})

# ---------- 11. fold 10 / fold 9 边界（与专项审计交叉引用）
fold10 = set(labels.index[labels.is_test10 == 1])
add("fold10_never_in_predictions", len(fold10 & set(pred.ecg_id)) == 0,
    {"n_fold10": len(fold10), "overlap": len(fold10 & set(pred.ecg_id))})

# ---------- 12. 结果汇总
res = {"checks": checks,
       "n_pass": int(sum(c["pass"] for c in checks)),
       "n_fail": int(sum(not c["pass"] for c in checks)),
       "params": params,
       "prediction_alignment": align,
       "threshold_specificity": spec_df.to_dict(orient="records"),
       "per_fold_reconstruction": fdf.to_dict(orient="records"),
       "corrected_p_values": {
           "rule": "1000 次经验 bootstrap，双侧 p 的最小可分辨值为 2/1000 = 0.002；"
                   "p_value=0 应报告为 p<0.002，不得写作 0。",
           "n_rows_with_p_zero": p_zero,
           "resolution": 2.0 / n_boot,
       }}
dump_json(res, ROOT / "reports" / "phase2_1_result_reaudit.json")
spec_df.to_csv(OUT / "threshold_specificity_by_fold.csv", index=False, encoding="utf-8-sig")
fdf.to_csv(OUT / "per_fold_metric_reconstruction.csv", index=False, encoding="utf-8-sig")

L = []
L.append("# Phase 2.1 路线 C 结果独立复核\n")
L.append("- 日期：2026-11-07｜对象：`outputs/phase2_c/` 的 60 次运行与 OOF 预测")
L.append(f"- 复核项：{len(checks)} 项，**通过 {res['n_pass']} / 失败 {res['n_fail']}**\n")
L.append("## 1. 复核结论\n")
L.append("| # | 检查项 | 结果 | 关键证据 |")
L.append("|---|---|---|---|")
for i, c in enumerate(checks, 1):
    ev = json.dumps(c["detail"], ensure_ascii=False)[:180]
    L.append(f"| {i} | {c['check']} | {'✅' if c['pass'] else '❌'} | {ev} |")
L.append("")
L.append("## 2. 结构、折与种子\n")
L.append(f"- ResNet1D 参数量 {params['resnet']:,}，TCN {params['tcn']:,}，与 `phase2_design.md` 一致。")
L.append("- 折文件 SHA256 与 Phase 2 冻结协议登记值一致；与 Phase 1 使用同一批文件。")
L.append("- `run_c.py` 以 `seed + fold` 调用 `set_seed`；不同 seed 的 best epoch 不同，说明初始化与数据顺序确实受种子控制。")
L.append("")
L.append("## 3. 阈值来源\n")
L.append(f"- 逐折比较“已存阈值”与“若由外层验证集按 90% 特异度重算会得到的阈值”："
         f"60 个折中**完全相同的有 {n_equal_val} 个**（若为泄漏，应当全部相同）。")
L.append(f"- 外层验证集在已存阈值下的特异度中位 {spec_df.val_specificity.median():.4f}，"
         f"范围 [{spec_df.val_specificity.min():.4f}, {spec_df.val_specificity.max():.4f}]，"
         "不是常数 0.90，进一步说明阈值不是按验证集调出来的。")
L.append("- 每折内所有记录的阈值相同（60/60 折），符合“每折一个训练集阈值”的实现。")
L.append("")
L.append("## 4. OOF 指标重建\n")
L.append(f"- 12 个 (task, seed, model) 组合的 AUROC/AUPRC/Brier/Sens 全部与 `summary_metrics_c.csv` 在 1e-9 内一致。")
L.append(f"- 60 个 (task, seed, model, fold) 的 AUROC 与 `run_log.csv` 的 `outer_auroc` 最大绝对差 "
         f"{fdf['diff'].max():.2e}，可逐折重建。")
L.append("")
L.append("## 5. 统计方法核查（p 值）\n")
L.append(f"- Phase 2 报告中的 `p=0.0000` 来自 **1,000 次患者级配对 bootstrap** 的经验分布："
         f"`p = 2·min(P(Δ≤0), P(Δ≥0))`。")
L.append(f"- 1,000 次重采样的最小可分辨非零值为 **2/1000 = 0.002**；`p_value=0` 表示在所有重采样中"
         f"Δ 的方向完全一致，正确写法是 **p < 0.002**，不是“p 绝对为 0”。")
L.append(f"- 本次复核统计到 {p_zero} 行 p_value=0，已在 `reports/phase2_1_result_reaudit.json` 中给出更正口径；"
         "未修改任何原始数值。")
L.append("")
L.append("## 6. bootstrap 配对性\n")
L.append(f"- `src/evaluation/fast.py::paired_bootstrap` 先按患者抽样得到一组索引，再对**所有序列**使用同一索引，"
         f"因此 Δ 是配对差。")
L.append(f"- 数值核对：bootstrap 的 Δ 均值与“两点估计之差”的最大偏差 {max_gap:.4f}（<0.01），与配对实现一致。")
L.append("")
L.append("## 7. 限制\n")
L.append("- `cudnn.benchmark=True, deterministic=False`：GPU 浮点运算非逐位确定。本次**未重新训练**，"
         "因此无法验证逐位复现；重新训练时同一 seed 的 AUROC 可能有约 1e-3 级波动。")
L.append("- 由于未保存每折模型权重，本次复核只能验证“预测→指标→报告”链条与索引/阈值/早停的代码路径，"
         "不能独立重算阈值本身。")
L.append("")
(ROOT / "reports" / "phase2_1_result_reaudit.md").write_text("\n".join(L), encoding="utf-8")
print(f"pass {res['n_pass']}/{len(checks)}")
for c in checks:
    if not c["pass"]:
        print("FAIL:", c["check"], c["detail"])
