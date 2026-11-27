# -*- coding: utf-8 -*-
"""Phase 4.3：统一 Table 7 的估计量（Δ=点估计，CI/p 沿用同一 bootstrap）。"""
from __future__ import annotations

import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.ecgbase.config import load_project_config  # noqa: E402
from src.evaluation.fast import fast_metrics  # noqa: E402

cfg = load_project_config()
P3 = ROOT / "outputs/phase3_final_test"
T = ROOT / "paper/phase4/tables"


def r4(x: float) -> float:
    return float(Decimal(str(x)).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP))


pred = pd.read_csv(P3 / "predictions/fold10_predictions.csv")
old = pd.read_csv(P3 / "metrics/fold10_deltas.csv")

cache = {}


def auroc_of(task: str, model: str) -> float:
    key = (task, model)
    if key not in cache:
        d = pred[(pred.task == task) & (pred.model == model)]
        piv = d.pivot_table(index="ecg_id", columns="seed", values="prob")
        thr = d.pivot_table(index="ecg_id", columns="seed", values="threshold")
        y = d.groupby("ecg_id").y.first().loc[piv.index].to_numpy()
        cache[key] = float(fast_metrics(y, piv.mean(axis=1).to_numpy(),
                                        thr.mean(axis=1).to_numpy())["auroc"])
    return cache[key]


rows = []
for _, r in old.iterrows():
    if r.metric != "auroc":
        continue
    a, b = [s.strip() for s in r.comparison.split(" - ", 1)]
    point = r4(auroc_of(r.task, a) - auroc_of(r.task, b))
    rows.append({"task": r.task, "comparison": r.comparison, "metric": "auroc",
                 "delta": point, "ci_low": r4(r.ci_low), "ci_high": r4(r.ci_high),
                 "p_value": r.p_value, "n_boot": int(r.n_boot), "p_str": r.p_str,
                 "delta_phase3_bootstrap_mean": r4(r.delta)})

df = pd.DataFrame(rows)
df.to_csv(ROOT / "reports/phase4_3_table7_unified.csv", index=False, encoding="utf-8-sig")
df.drop(columns=["delta_phase3_bootstrap_mean"]).to_csv(T / "t7_fold10_deltas.csv",
                                                        index=False, encoding="utf-8-sig")

# 与 S1 对照
s1 = pd.read_csv(ROOT / "reports/phase4_2_sensitivity_paired.csv")
s1 = s1[(s1.metric == "auroc") & (s1.scope == "all_2198")]
m = df.merge(s1[["task", "comparison", "delta"]], on=["task", "comparison"],
             suffixes=("_t7", "_s1"))
m["diff"] = (m.delta_t7 - m.delta_s1).abs()
print(m.to_string(index=False))
print("max |T7 - S1| =", m["diff"].max())
chg = int((df["delta"].to_numpy() != df["delta_phase3_bootstrap_mean"].to_numpy()).sum())
print("changed vs Phase 3 bootstrap mean:", chg)
