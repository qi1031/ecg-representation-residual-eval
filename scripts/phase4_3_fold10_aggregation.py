# -*- coding: utf-8 -*-
"""Phase 4.3 任务D 补充：fold 10 的单 seed AUROC 均值 vs seed 平均预测。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

p = pd.read_csv(ROOT / "outputs/phase3_final_test/predictions/fold10_predictions.csv")
rows = []
for (task, model), d in p.groupby(["task", "model"]):
    per_seed = [roc_auc_score(g.y, g.prob) for _, g in d.groupby("seed")]
    ens = d.groupby("ecg_id").agg(y=("y", "first"), prob=("prob", "mean"))
    rows.append({"task": task, "model": model,
                 "per_seed_mean": round(float(np.mean(per_seed)), 4),
                 "per_seed_sd": round(float(np.std(per_seed, ddof=1)), 4),
                 "seed_avg_pred": round(float(roc_auc_score(ens.y, ens.prob)), 4)})
df = pd.DataFrame(rows).sort_values(["task", "model"])
df.to_csv(ROOT / "reports/phase4_3_fold10_aggregation.csv", index=False, encoding="utf-8-sig")
print(df.to_string(index=False))
