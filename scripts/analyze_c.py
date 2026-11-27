# -*- coding: utf-8 -*-
"""Phase 2 分析：C 与 Phase 1 的 A/B/A+B 在同一折上配对比较。

输出：
  outputs/phase2_c/metrics/summary_metrics_c.csv
  outputs/phase2_c/metrics/seed_aggregate_c.csv
  outputs/phase2_c/metrics/bootstrap_ci_c.csv
  outputs/phase2_c/metrics/deltas_c.csv
  outputs/phase2_c/metrics/delta_summary_c.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from src.ecgbase.config import dump_json, load_project_config  # noqa: E402
from src.evaluation.fast import METRICS, fast_metrics, paired_bootstrap  # noqa: E402

cfg = load_project_config()
exp = yaml.safe_load((ROOT / "configs" / "phase2.yaml").read_text(encoding="utf-8"))
P2 = cfg.output_root.parent / "phase2_c"
M = P2 / "metrics"
n_boot = int(exp["evaluation"]["bootstrap_reps"])

c_pred = pd.read_csv(P2 / "predictions" / "oof_predictions_c.csv")
p1 = pd.read_csv(cfg.output_root / "predictions" / "oof_predictions.csv")

summary, ci_rows, delta_rows = [], [], []
for task in exp["labels"]:
    for model in ("resnet", "tcn"):
        for seed in exp["seeds"]:
            dc = c_pred[(c_pred.task == task) & (c_pred.model == model) & (c_pred.seed == seed)]
            if dc.empty:
                continue
            piv_c = dc.set_index("ecg_id")
            y = piv_c["y"].to_numpy()
            g = piv_c["patient_id"].to_numpy()
            preds = {"C": piv_c["prob"].to_numpy(), "thr_C": None}
            thr = {"C": piv_c["threshold"].to_numpy()}
            base = p1[(p1.task == task) & (p1.seed == seed) & (p1.model == "hgb")]
            for grp in ("A", "B", "A+B"):
                dg = base[base.group == grp].set_index("ecg_id")
                assert set(dg.index) == set(piv_c.index), "折不一致"
                preds[grp] = dg.loc[piv_c.index, "prob"].to_numpy()
                thr[grp] = dg.loc[piv_c.index, "threshold"].to_numpy()
            preds.pop("thr_C")

            point, boot = paired_bootstrap(y, preds, thr, g, n_boot=n_boot,
                                           seed=exp["evaluation"]["bootstrap_seed"] + seed % 1000)
            for k in preds:
                summary.append({"task": task, "model_c": model, "seed": seed, "group": k,
                                "n": int(len(y)), "n_pos": int(y.sum()), **point[k]})
                for m in METRICS:
                    vals = np.asarray(boot[k][m])
                    if len(vals) >= 10:
                        ci_rows.append({"task": task, "model_c": model, "seed": seed,
                                        "group": k, "metric": m,
                                        "ci_low": float(np.percentile(vals, 2.5)),
                                        "ci_high": float(np.percentile(vals, 97.5))})
            for cmp_ in ("A", "B", "A+B"):
                for m in METRICS:
                    a = np.asarray(boot[cmp_][m])
                    c = np.asarray(boot["C"][m])
                    n = min(len(a), len(c))
                    if n < 10:
                        continue
                    dd = c[:n] - a[:n]
                    pval = 2 * min((dd <= 0).mean(), (dd >= 0).mean())
                    delta_rows.append({"task": task, "model_c": model, "seed": seed,
                                       "comparison": f"C-{cmp_}", "metric": m,
                                       "delta": float(np.mean(dd)),
                                       "ci_low": float(np.percentile(dd, 2.5)),
                                       "ci_high": float(np.percentile(dd, 97.5)),
                                       "p_value": float(min(1.0, pval)), "n_boot": int(n)})

s = pd.DataFrame(summary)
d = pd.DataFrame(delta_rows)
s.to_csv(M / "summary_metrics_c.csv", index=False, encoding="utf-8-sig")
d.to_csv(M / "deltas_c.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(ci_rows).to_csv(M / "bootstrap_ci_c.csv", index=False, encoding="utf-8-sig")

agg = (s.groupby(["task", "model_c", "group"])
       .agg(auroc_mean=("auroc", "mean"), auroc_sd=("auroc", "std"),
            auprc_mean=("auprc", "mean"), auprc_sd=("auprc", "std"),
            sens_mean=("sensitivity_at_90spec", "mean"),
            brier_mean=("brier", "mean"))
       .reset_index())
agg.to_csv(M / "seed_aggregate_c.csv", index=False, encoding="utf-8-sig")

dsum = []
for (task, model, comp), grp in d.groupby(["task", "model_c", "comparison"]):
    row = {"task": task, "model_c": model, "comparison": comp}
    for m in METRICS:
        sub = grp[grp.metric == m]
        if sub.empty:
            continue
        row[f"{m}_delta"] = float(sub["delta"].mean())
        row[f"{m}_ci_low"] = float(sub["ci_low"].min())
        row[f"{m}_ci_high"] = float(sub["ci_high"].max())
        row[f"{m}_p_max"] = float(sub["p_value"].max())
    dsum.append(row)
pd.DataFrame(dsum).to_csv(M / "delta_summary_c.csv", index=False, encoding="utf-8-sig")

print(agg.to_string(index=False))
print(pd.DataFrame(dsum).to_string(index=False))
