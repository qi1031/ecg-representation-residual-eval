# -*- coding: utf-8 -*-
"""Phase 4.5B：Georgia 与 PTB-XL fold 10 的描述性对比。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scripts.phase4_5b_metrics import METRICS, MODELS, metrics  # noqa: E402

OUT = ROOT / "outputs/phase4_5_georgia_cd"
R = ROOT / "reports"
KEY = {"A-HGB": "A-hgb", "B-HGB": "B-hgb", "A+B-HGB": "A+B-hgb",
       "C-original-ResNet1D": "C-original-resnet",
       "C-original-TCN": "C-original-tcn",
       "C-only-ResNet1D": "C-only-resnet", "C-only-TCN": "C-only-tcn",
       "C+A+B-ResNet1D": "C+A+B-resnet", "C+A+B-TCN": "C+A+B-tcn"}

met = pd.read_csv(R / "phase4_5B_georgia_metric_summary.csv", encoding="utf-8-sig")
f10 = pd.read_csv(ROOT / "outputs/phase3_final_test/predictions/fold10_predictions.csv",
                  encoding="utf-8-sig")
f10 = f10[f10.task == "CD"].copy()
f10p = f10.pivot_table(index=["ecg_id", "y"], columns=["model", "seed"], values="prob")
f10t = f10.groupby(["model", "seed"]).threshold.first()
yy = f10p.index.get_level_values("y").to_numpy(int)
rows = []
for m in MODELS:
    key = KEY[m]
    ps = [f10p[(key, s)].to_numpy(float) for s in (20251019, 20251020, 20251021)]
    pp = np.mean(ps, axis=0)
    tt = float(np.mean([f10t.loc[(key, s)] for s in (20251019, 20251020, 20251021)]))
    mm = metrics(yy, pp, tt)
    ga = met[(met.model_name == m) & (met.aggregation == "seed_averaged")].iloc[0]
    rows.append({"model_name": m, "fold10_n": len(yy), "fold10_n_pos": int(yy.sum()),
                 "fold10_prevalence": float(yy.mean()), "fold10_threshold_mean": tt,
                 **{f"fold10_{k}": v for k, v in mm.items()},
                 "georgia_n": 7464, "georgia_n_pos": 2129,
                 "georgia_prevalence": 2129 / 7464,
                 "georgia_threshold_mean": float(ga.threshold),
                 **{f"georgia_{k}": float(ga[k]) for k in METRICS},
                 **{f"delta_georgia_minus_fold10_{k}": float(ga[k]) - mm[k]
                    for k in METRICS}})
df = pd.DataFrame(rows)
df.to_csv(R / "phase4_5B_georgia_vs_fold10.csv", index=False, encoding="utf-8-sig")
print(df[["model_name", "fold10_auroc", "georgia_auroc", "delta_georgia_minus_fold10_auroc",
          "fold10_sensitivity_at_frozen_threshold",
          "georgia_sensitivity_at_frozen_threshold",
          "fold10_specificity", "georgia_specificity"]].to_string(index=False))
