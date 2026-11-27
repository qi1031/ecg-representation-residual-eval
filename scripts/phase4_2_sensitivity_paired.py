# -*- coding: utf-8 -*-
"""Phase 4.2 任务3：主比较在两种口径（2,198 / 2,158）下的 AUROC 与 AUPRC 配对敏感性。

使用与 Table 7 相同的 seed-ensemble 预测、患者级配对 bootstrap（1000 次，seed=20251019）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from decimal import Decimal, ROUND_HALF_UP  # noqa: E402
import pandas as pd  # noqa: E402

from src.ecgbase.config import dump_json, load_project_config  # noqa: E402
from src.evaluation.fast import fast_metrics  # noqa: E402

cfg = load_project_config()
P3 = ROOT / "outputs/phase3_final_test"
labels = pd.read_parquet(cfg.data_root / "labels.parquet")
pred = pd.read_csv(P3 / "predictions/fold10_predictions.csv")
nd = set(labels.index[(labels.is_test10 == 1) & (labels.has_diagnostic == 0)])

COMPARISONS = {
    "MI": [("C-only-resnet", "C+A+B-resnet"),
           ("C-original-resnet", "C-only-resnet"),
           ("C-original-resnet", "A+B-hgb"),
           ("C-only-resnet", "A+B-hgb")],
    "CD": [("A-hgb", "A+B-hgb"),
           ("C-only-resnet", "C+A+B-resnet"),
           ("C-original-resnet", "A+B-hgb"),
           ("C-only-resnet", "A+B-hgb")],
}
def r4(x: float) -> float:
    """四舍五入到 4 位（half-up），与 Phase 3 报告保持一致。"""
    return float(Decimal(str(x)).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP))

SEED = 20251019
N_BOOT = 1000


def series(task, model):
    d = pred[(pred.task == task) & (pred.model == model)]
    piv = d.pivot_table(index="ecg_id", columns="seed", values="prob")
    thr = d.pivot_table(index="ecg_id", columns="seed", values="threshold")
    return piv.index, piv.mean(axis=1).to_numpy(), thr.mean(axis=1).to_numpy()


def boot_delta(y, pa, pb, ta, tb, g, n_boot=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    uniq = np.unique(g)
    idx_by = {u: np.where(g == u)[0] for u in uniq}
    out = {"auroc": [], "auprc": []}
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by[u] for u in pick])
        yy = y[idx]
        if yy.sum() == 0 or yy.sum() == len(yy):
            continue
        ma = fast_metrics(yy, pa[idx], ta[idx])
        mb = fast_metrics(yy, pb[idx], tb[idx])
        for k in out:
            if np.isfinite(ma[k]) and np.isfinite(mb[k]):
                out[k].append(mb[k] - ma[k])
    return out


rows = []
for task, comps in COMPARISONS.items():
    # 统一索引（同任务所有模型应有相同 ecg_id 集合）
    ids_a, _, _ = series(task, comps[0][0])
    y_all = labels.loc[ids_a, task].to_numpy().astype(int)
    g = labels.loc[ids_a, "patient_id"].to_numpy()
    keep = np.array([i not in nd for i in ids_a])
    for a, b in comps:
        ids_a2, pa, ta = series(task, a)
        ids_b2, pb, tb = series(task, b)
        assert set(ids_a2) == set(ids_b2) == set(ids_a)
        # 对齐顺序
        pb = pd.Series(pb, index=ids_b2).loc[ids_a2].to_numpy()
        tb = pd.Series(tb, index=ids_b2).loc[ids_a2].to_numpy()
        for scope, mask in (("all_2198", np.ones(len(y_all), bool)), ("analysable_2158", keep)):
            yy, gg = y_all[mask], g[mask]
            ma = fast_metrics(yy, pa[mask], ta[mask])
            mb = fast_metrics(yy, pb[mask], tb[mask])
            bd = boot_delta(yy, pa[mask], pb[mask], ta[mask], tb[mask], gg)
            for metric in ("auroc", "auprc"):
                d = np.asarray(bd[metric])
                lo, hi = (np.percentile(d, [2.5, 97.5]) if len(d) >= 10 else (np.nan, np.nan))
                p = 2 * min((d <= 0).mean(), (d >= 0).mean()) if len(d) >= 10 else np.nan
                rows.append({
                    "task": task, "scope": scope, "comparison": f"{b} - {a}",
                    "metric": metric, "model_a": a, "model_b": b,
                    "point_a": r4(float(ma[metric])), "point_b": r4(float(mb[metric])),
                    "delta": r4(float(mb[metric] - ma[metric])),
                    "boot_mean": r4(float(np.mean(d))) if len(d) else np.nan,
                    "ci_low": r4(float(lo)) if len(d) else np.nan,
                    "ci_high": r4(float(hi)) if len(d) else np.nan,
                    "p": round(float(p), 4) if np.isfinite(p) else np.nan,
                    "p_str": ("p < 0.002" if p == 0 else f"p = {p:.3f}") if np.isfinite(p) else "NA",
                    "n_boot": int(len(d)),
                })

df = pd.DataFrame(rows)
df.to_csv(ROOT / "reports" / "phase4_2_sensitivity_paired.csv", index=False, encoding="utf-8-sig")

# 方向/显著性变化判定（同一比较、同一指标，跨口径）
summary = []
for (task, comp, metric), grp in df.groupby(["task", "comparison", "metric"]):
    a = grp[grp.scope == "all_2198"].iloc[0]
    b = grp[grp.scope == "analysable_2158"].iloc[0]
    dir_change = bool(np.sign(a.delta) != np.sign(b.delta))
    sig_a = (a.ci_low > 0) or (a.ci_high < 0)
    sig_b = (b.ci_low > 0) or (b.ci_high < 0)
    summary.append({"task": task, "comparison": comp, "metric": metric,
                    "delta_all": a.delta, "ci_all": f"[{a.ci_low}, {a.ci_high}]", "p_all": a.p_str,
                    "delta_2158": b.delta, "ci_2158": f"[{b.ci_low}, {b.ci_high}]", "p_2158": b.p_str,
                    "direction_changed": dir_change,
                    "significance_changed": bool(sig_a != sig_b)})

sm = pd.DataFrame(summary)
sm.to_csv(ROOT / "reports" / "phase4_2_sensitivity_summary.csv", index=False, encoding="utf-8-sig")
dump_json({"n_boot": N_BOOT, "seed": SEED, "rows": summary},
          ROOT / "reports" / "phase4_2_sensitivity_paired.json")
print(df.to_string(index=False))
print("\n--- changes ---")
print(sm[(sm.direction_changed) | (sm.significance_changed)].to_string(index=False))
print("n direction changes:", int(sm.direction_changed.sum()),
      "| n significance changes:", int(sm.significance_changed.sum()))
