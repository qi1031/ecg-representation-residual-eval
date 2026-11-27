# -*- coding: utf-8 -*-
"""阶段 8：汇总 OOF 预测、患者级 cluster bootstrap、配对增量分析。

输出：
  outputs/phase1_mve/metrics/summary_metrics.csv
  outputs/phase1_mve/metrics/bootstrap_ci.csv
  outputs/phase1_mve/metrics/deltas.csv
  outputs/phase1_mve/metrics/analysis.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import rankdata  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402

from src.ecgbase.config import dump_json, load_experiment_config, load_project_config  # noqa: E402

METRICS = ("auroc", "auprc", "sensitivity_at_90spec", "brier")


def fast_metrics(y: np.ndarray, p: np.ndarray, thr: np.ndarray) -> dict:
    n1 = int(y.sum())
    n0 = len(y) - n1
    out = {"auroc": float("nan"), "auprc": float("nan"),
           "sensitivity_at_90spec": float("nan"),
           "brier": float(np.mean((p - y) ** 2))}
    if n1 > 0 and n0 > 0:
        r = rankdata(p)
        out["auroc"] = float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
        out["auprc"] = float(average_precision_score(y, p))
        pred = (p >= thr).astype(int)
        out["sensitivity_at_90spec"] = float(pred[y == 1].mean()) if n1 else float("nan")
    return out


def main() -> int:
    cfg = load_project_config()
    exp = load_experiment_config()
    out = cfg.output_root / "metrics"
    pred = pd.read_csv(cfg.output_root / "predictions" / "oof_predictions.csv")
    n_boot = int(exp["evaluation"]["bootstrap_reps"])
    target = exp["evaluation"]["target_specificity"]

    summary_rows, ci_rows, delta_rows = [], [], []
    detail = {}

    for task in exp["labels"]:
        for model in ("logreg", "hgb"):
            for seed in exp["evaluation"]["seeds"]:
                d = pred[(pred.task == task) & (pred.model == model) & (pred.seed == seed)]
                if d.empty:
                    continue
                piv_p = d.pivot(index="ecg_id", columns="group", values="prob")
                piv_t = d.pivot(index="ecg_id", columns="group", values="threshold")
                y = d.drop_duplicates("ecg_id").set_index("ecg_id").loc[piv_p.index, "y"].to_numpy()
                g = d.drop_duplicates("ecg_id").set_index("ecg_id").loc[piv_p.index, "patient_id"].to_numpy()
                groups = ["baseline", "A", "B", "A+B"]
                P = {k: piv_p[k].to_numpy() for k in groups}
                T = {k: piv_t[k].to_numpy() for k in groups}

                for k in groups:
                    m = fast_metrics(y, P[k], T[k])
                    summary_rows.append({"task": task, "model": model, "group": k,
                                         "seed": seed, "n": int(len(y)), "n_pos": int(y.sum()),
                                         **m})

                # 配对 bootstrap（按患者）
                rng = np.random.default_rng(exp["evaluation"]["bootstrap_seed"] + seed % 1000)
                uniq = np.unique(g)
                idx_by = {u: np.where(g == u)[0] for u in uniq}
                boot = {k: {mm: [] for mm in METRICS} for k in groups}
                for _ in range(n_boot):
                    pick = rng.choice(uniq, size=len(uniq), replace=True)
                    idx = np.concatenate([idx_by[u] for u in pick])
                    yy = y[idx]
                    if yy.sum() == 0 or yy.sum() == len(yy):
                        continue
                    for k in groups:
                        mm = fast_metrics(yy, P[k][idx], T[k][idx])
                        for name, v in mm.items():
                            if np.isfinite(v):
                                boot[k][name].append(v)
                for k in groups:
                    for name in METRICS:
                        vals = np.asarray(boot[k][name])
                        if len(vals) < 10:
                            continue
                        ci_rows.append({"task": task, "model": model, "group": k, "seed": seed,
                                        "metric": name, "point": float(np.mean(vals)),
                                        "ci_low": float(np.percentile(vals, 2.5)),
                                        "ci_high": float(np.percentile(vals, 97.5)),
                                        "n_boot": int(len(vals))})
                # 配对增量
                for ref, cmp_ in (("A", "B"), ("A", "A+B")):
                    for name in METRICS:
                        a = np.asarray(boot[ref][name])
                        b = np.asarray(boot[cmp_][name])
                        n = min(len(a), len(b))
                        if n < 10:
                            continue
                        dd = b[:n] - a[:n]
                        pval = 2 * min((dd <= 0).mean(), (dd >= 0).mean())
                        delta_rows.append({
                            "task": task, "model": model, "seed": seed,
                            "comparison": f"{cmp_}-{ref}", "metric": name,
                            "delta": float(np.mean(dd)),
                            "ci_low": float(np.percentile(dd, 2.5)),
                            "ci_high": float(np.percentile(dd, 97.5)),
                            "p_value": float(min(1.0, pval)),
                            "n_boot": int(n),
                        })
                detail[f"{task}|{model}|{seed}"] = {
                    "n": int(len(y)), "n_pos": int(y.sum()),
                    "prevalence": float(y.mean())}

    s = pd.DataFrame(summary_rows)
    c = pd.DataFrame(ci_rows)
    dl = pd.DataFrame(delta_rows)
    s.to_csv(out / "summary_metrics.csv", index=False, encoding="utf-8-sig")
    c.to_csv(out / "bootstrap_ci.csv", index=False, encoding="utf-8-sig")
    dl.to_csv(out / "deltas.csv", index=False, encoding="utf-8-sig")
    dump_json({"detail": detail, "n_boot": n_boot, "target_specificity": target},
              out / "analysis.json")

    # 种子汇总
    agg = (s.groupby(["task", "model", "group"])
           .agg(auroc_mean=("auroc", "mean"), auroc_sd=("auroc", "std"),
                auprc_mean=("auprc", "mean"), auprc_sd=("auprc", "std"),
                sens_mean=("sensitivity_at_90spec", "mean"),
                brier_mean=("brier", "mean"), n=("n", "first"), n_pos=("n_pos", "first"))
           .reset_index())
    agg.to_csv(out / "seed_aggregate.csv", index=False, encoding="utf-8-sig")

    # 增量汇总（跨 seed 平均 + 合并 bootstrap 分位）
    dsum = []
    for (task, model, comp_), grp in dl.groupby(["task", "model", "comparison"]):
        row = {"task": task, "model": model, "comparison": comp_}
        for name in METRICS:
            sub = grp[grp.metric == name]
            if sub.empty:
                continue
            row[f"{name}_delta"] = float(sub["delta"].mean())
            row[f"{name}_ci_low"] = float(sub["ci_low"].min())
            row[f"{name}_ci_high"] = float(sub["ci_high"].max())
            row[f"{name}_p_max"] = float(sub["p_value"].max())
        dsum.append(row)
    pd.DataFrame(dsum).to_csv(out / "delta_summary.csv", index=False, encoding="utf-8-sig")

    print(agg.to_string(index=False))
    print(pd.DataFrame(dsum).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
