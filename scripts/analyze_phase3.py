# -*- coding: utf-8 -*-
"""Phase 3 分析：fold 10 指标、患者级配对 bootstrap、确认性比较。

seed 处理：先报告每个 seed；汇总用三 seed 概率平均（不以 seed 为独立样本）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.ecgbase.config import dump_json, load_project_config  # noqa: E402
from src.evaluation.fast import METRICS, fast_metrics, paired_bootstrap  # noqa: E402
from src.evaluation.metrics import format_p  # noqa: E402

cfg = load_project_config()
P3 = ROOT / "outputs" / "phase3_final_test"
R = ROOT / "reports"
N_BOOT = 1000

pred = pd.read_csv(P3 / "predictions" / "fold10_predictions.csv")
labels = pd.read_parquet(cfg.data_root / "labels.parquet")

rows, ci_rows, delta_rows = [], [], []
store = {}
for task in ("MI", "CD"):
    d = pred[pred.task == task]
    models = sorted(d.model.unique())
    piv = d.pivot_table(index="ecg_id", columns=["model", "seed"], values="prob")
    thr = d.pivot_table(index="ecg_id", columns=["model", "seed"], values="threshold")
    ids = piv.index
    y = labels.loc[ids, task].to_numpy().astype(int)
    g = labels.loc[ids, "patient_id"].to_numpy()

    series, thr_series = {}, {}
    for m in models:
        p_seeds = np.column_stack([piv[(m, s)].to_numpy() for s in (20251019, 20251020, 20251021)])
        t_seeds = np.column_stack([thr[(m, s)].to_numpy() for s in (20251019, 20251020, 20251021)])
        series[m] = p_seeds.mean(axis=1)
        thr_series[m] = t_seeds.mean(axis=1)
        for j, s in enumerate((20251019, 20251020, 20251021)):
            rows.append({"task": task, "model": m, "seed": int(s), "aggregation": "per_seed",
                         "auroc": fast_metrics(y, p_seeds[:, j], t_seeds[:, j])["auroc"],
                         "auprc": fast_metrics(y, p_seeds[:, j], t_seeds[:, j])["auprc"],
                         "sensitivity_at_90spec": fast_metrics(y, p_seeds[:, j], t_seeds[:, j])["sensitivity_at_90spec"],
                         "brier": fast_metrics(y, p_seeds[:, j], t_seeds[:, j])["brier"]})
        mm = fast_metrics(y, series[m], thr_series[m])
        rows.append({"task": task, "model": m, "seed": -1, "aggregation": "seed_ensemble", **mm})

    point, boot = paired_bootstrap(y, series, thr_series, g, n_boot=N_BOOT, seed=20251019)
    store[task] = {"y": y, "g": g, "point": point, "boot": boot,
                   "series": series, "thr": thr_series, "ids": ids}
    for m in models:
        for met in METRICS:
            v = np.asarray(boot[m][met])
            if len(v) >= 10:
                ci_rows.append({"task": task, "model": m, "metric": met,
                                "point": float(point[m][met]),
                                "ci_low": float(np.percentile(v, 2.5)),
                                "ci_high": float(np.percentile(v, 97.5)),
                                "n_boot": int(len(v))})

    pairs = []
    for a, b in [("C+A+B-resnet", "C-only-resnet"), ("C+A+B-tcn", "C-only-tcn"),
                 ("C-only-resnet", "C-original-resnet"), ("C-only-tcn", "C-original-tcn"),
                 ("C-original-resnet", "C-original-tcn"),
                 ("A+B-hgb", "C-original-resnet"), ("A+B-hgb", "C-only-resnet")]:
        if a in series and b in series:
            pairs.append((a, b))
    for a, b in pairs:
        for met in METRICS:
            va = np.asarray(boot[a][met])
            vb = np.asarray(boot[b][met])
            n = min(len(va), len(vb))
            if n < 10:
                continue
            dd = va[:n] - vb[:n]
            pval = 2 * min((dd <= 0).mean(), (dd >= 0).mean())
            delta_rows.append({"task": task, "comparison": f"{a} - {b}", "metric": met,
                               "delta": float(np.mean(dd)),
                               "ci_low": float(np.percentile(dd, 2.5)),
                               "ci_high": float(np.percentile(dd, 97.5)),
                               "p_value": float(min(1.0, pval)), "n_boot": int(n),
                               "p_str": format_p(float(min(1.0, pval)), N_BOOT)})

s = pd.DataFrame(rows)
d = pd.DataFrame(delta_rows)
s.to_csv(P3 / "metrics" / "fold10_metrics.csv", index=False, encoding="utf-8-sig")
d.to_csv(P3 / "metrics" / "fold10_deltas.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(ci_rows).to_csv(R / "phase3_final_test_bootstrap.csv",
                             index=False, encoding="utf-8-sig")
pred.to_csv(R / "phase3_final_test_predictions.csv", index=False, encoding="utf-8-sig")

# 结果 JSON
ens = s[s.aggregation == "seed_ensemble"].pivot_table(index="task", columns="model", values="auroc")
res = {
    "n_records": int(len(pred.ecg_id.unique())),
    "n_patients": int(labels.loc[pred.ecg_id.unique(), "patient_id"].nunique()),
    "n_boot": N_BOOT,
    "seed_ensemble_auroc": json.loads(ens.round(6).to_json()),
    "delta_summary": json.loads(
        d[d.metric == "auroc"][["task", "comparison", "delta", "ci_low", "ci_high", "p_str"]]
        .round(6).to_json(orient="records")),
}
dump_json(res, R / "phase3_final_test_result.json")

print(ens.round(4).to_string())
print(d[d.metric == "auroc"][["task", "comparison", "delta", "ci_low", "ci_high", "p_str"]]
      .round(4).to_string(index=False))
