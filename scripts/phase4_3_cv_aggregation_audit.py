# -*- coding: utf-8 -*-
"""Phase 4.3 任务D：只读排查
1) 融合头早停集是否与外层测试折重叠；
2) CV 指标是"单 seed AUROC 的均值"还是"seed 平均预测的 AUROC"；
3) 在统一聚合口径下重算 C-only vs C-original。
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from src.ecgbase.config import dump_json, load_project_config  # noqa: E402

cfg = load_project_config()
EMB = ROOT / "outputs/phase2_dprime/embeddings"

# ---------- 1. 泄漏检查 ----------
leak = []
for f in sorted(glob.glob(str(EMB / "*_b.npz"))):
    zb = np.load(f)
    za = np.load(f.replace("_b.npz", "_a.npz"))
    itr, iva, tr, va = za["inner_tr_idx"], za["inner_va_idx"], zb["tr_idx"], zb["va_idx"]
    leak.append({
        "file": Path(f).name,
        "n_tr": len(tr), "n_va": len(va), "n_inner_tr": len(itr), "n_inner_va": len(iva),
        "inner_va_in_outer_tr": int(len(np.intersect1d(iva, tr))),
        "inner_va_in_outer_va": int(len(np.intersect1d(iva, va))),
        "inner_va_size_eq": len(iva),
    })
lk = pd.DataFrame(leak)
summary_leak = {
    "n_files": int(len(lk)),
    "max_inner_va_in_outer_va": int(lk.inner_va_in_outer_va.max()),
    "min_inner_va_in_outer_tr": float(lk.inner_va_in_outer_tr.min() / lk.inner_va_size_eq.min()),
    "all_inner_va_within_outer_tr": bool((lk.inner_va_in_outer_tr == lk.n_inner_va).all()),
}

# ---------- 2/3. 聚合口径 ----------
dp = pd.read_csv(ROOT / "outputs/phase2_dprime/predictions/oof_predictions.csv")
p2 = pd.read_csv(ROOT / "outputs/phase2_c/predictions/oof_predictions_c.csv")

rows = []
for task in ("MI", "CD"):
    for arch in ("resnet", "tcn"):
        for grp in ("C-only", "C+A+B"):
            d = dp[(dp.task == task) & (dp.arch == arch) & (dp.group == grp)]
            per_seed = [roc_auc_score(g.y, g.prob) for _, g in d.groupby("seed")]
            ens = d.groupby("ecg_id").agg(y=("y", "first"), prob=("prob", "mean"))
            rows.append({"task": task, "arch": arch, "series": grp,
                         "per_seed_mean": round(float(np.mean(per_seed)), 4),
                         "per_seed_sd": round(float(np.std(per_seed, ddof=1)), 4),
                         "seed_avg_pred": round(float(roc_auc_score(ens.y, ens.prob)), 4)})
        for model in ("resnet", "tcn"):
            d = p2[(p2.task == task) & (p2.model == model)]
            per_seed = [roc_auc_score(g.y, g.prob) for _, g in d.groupby("seed")]
            ens = d.groupby("ecg_id").agg(y=("y", "first"), prob=("prob", "mean"))
            rows.append({"task": task, "arch": arch, "series": f"C-original-{model}",
                         "per_seed_mean": round(float(np.mean(per_seed)), 4),
                         "per_seed_sd": round(float(np.std(per_seed, ddof=1)), 4),
                         "seed_avg_pred": round(float(roc_auc_score(ens.y, ens.prob)), 4)})

agg = pd.DataFrame(rows)
agg.to_csv(ROOT / "reports/phase4_3_cv_aggregation_audit.csv", index=False, encoding="utf-8-sig")
dump_json({"leakage": summary_leak, "comparison": rows},
          ROOT / "reports/phase4_3_cv_aggregation_audit.json")
print("leakage:", summary_leak)
print(agg.pivot_table(index=["task", "arch", "series"], values=["per_seed_mean", "seed_avg_pred"]).to_string())
