# -*- coding: utf-8 -*-
"""D′ 阶段 3：指标、患者级配对 bootstrap、消融与 G4 判定。"""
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
from src.evaluation.fast import METRICS, paired_bootstrap  # noqa: E402
from src.evaluation.metrics import format_p  # noqa: E402

cfg = load_project_config()
exp = yaml.safe_load((ROOT / "configs" / "phase2.yaml").read_text(encoding="utf-8"))
OUT = ROOT / "outputs" / "phase2_dprime"
M = OUT / "metrics"
R = ROOT / "reports"
N_BOOT = 1000

pred = pd.read_csv(OUT / "predictions" / "oof_predictions.csv")
p2 = pd.read_csv(ROOT / "outputs" / "phase2_c" / "predictions" / "oof_predictions_c.csv")
p1 = pd.read_csv(cfg.output_root / "predictions" / "oof_predictions.csv")
labels = pd.read_parquet(cfg.data_root / "labels.parquet")

GROUPS = ["C-only", "C+A", "C+B", "C+A+B"]
rows, ci_rows, delta_rows = [], [], []
series_store = {}

for task in exp["labels"]:
    for seed in exp["seeds"]:
        for arch in ("resnet", "tcn"):
            d = pred[(pred.task == task) & (pred.seed == seed) & (pred.arch == arch)]
            piv = d.pivot(index="ecg_id", columns="group", values="prob")
            thr = d.pivot(index="ecg_id", columns="group", values="threshold")
            ids = piv.index
            y = d.drop_duplicates("ecg_id").set_index("ecg_id").loc[ids, "y"].to_numpy()
            g = d.drop_duplicates("ecg_id").set_index("ecg_id").loc[ids, "patient_id"].to_numpy()

            preds = {k: piv[k].to_numpy() for k in GROUPS}
            thrs = {k: thr[k].to_numpy() for k in GROUPS}
            # C-original（同架构）
            co = p2[(p2.task == task) & (p2.seed == seed) & (p2.model == arch)].set_index("ecg_id")
            assert set(co.index) == set(ids)
            preds["C-original"] = co.loc[ids, "prob"].to_numpy()
            thrs["C-original"] = co.loc[ids, "threshold"].to_numpy()
            # Phase 1 手工特征（HGB）
            for grp in ("A", "B", "A+B"):
                dg = p1[(p1.task == task) & (p1.seed == seed) & (p1.model == "hgb") &
                        (p1.group == grp)].set_index("ecg_id")
                assert set(dg.index) == set(ids)
                preds[grp] = dg.loc[ids, "prob"].to_numpy()
                thrs[grp] = dg.loc[ids, "threshold"].to_numpy()

            point, boot = paired_bootstrap(y, preds, thrs, g, n_boot=N_BOOT,
                                           seed=20251019 + seed % 1000)
            for k in preds:
                rows.append({"task": task, "seed": int(seed), "arch": arch, "series": k,
                             "n": int(len(y)), "n_pos": int(y.sum()), **point[k]})
            series_store.setdefault(f"{task}|{arch}", []).append(
                {"seed": int(seed), "y": y, "g": g, "point": point, "boot": boot,
                 "preds": {k: v.copy() for k, v in preds.items()},
                 "thrs": {k: v.copy() for k, v in thrs.items()}})

            for cmp_ in ("C-only", "C-original", "A+B", "A", "B"):
                for m in METRICS:
                    a = np.asarray(boot[cmp_][m])
                    c = np.asarray(boot["C+A+B"][m])
                    n = min(len(a), len(c))
                    if n < 10:
                        continue
                    dd = c[:n] - a[:n]
                    pval = 2 * min((dd <= 0).mean(), (dd >= 0).mean())
                    delta_rows.append({"task": task, "seed": int(seed), "arch": arch,
                                       "comparison": f"C+A+B - {cmp_}", "metric": m,
                                       "delta": float(np.mean(dd)),
                                       "ci_low": float(np.percentile(dd, 2.5)),
                                       "ci_high": float(np.percentile(dd, 97.5)),
                                       "p_value": float(min(1.0, pval)), "n_boot": int(n)})
            for grp in ("C+A", "C+B"):
                for m in METRICS:
                    a = np.asarray(boot["C-only"][m])
                    c = np.asarray(boot[grp][m])
                    n = min(len(a), len(c))
                    if n < 10:
                        continue
                    dd = c[:n] - a[:n]
                    pval = 2 * min((dd <= 0).mean(), (dd >= 0).mean())
                    delta_rows.append({"task": task, "seed": int(seed), "arch": arch,
                                       "comparison": f"{grp} - C-only", "metric": m,
                                       "delta": float(np.mean(dd)),
                                       "ci_low": float(np.percentile(dd, 2.5)),
                                       "ci_high": float(np.percentile(dd, 97.5)),
                                       "p_value": float(min(1.0, pval)), "n_boot": int(n)})

s = pd.DataFrame(rows)
d = pd.DataFrame(delta_rows)
s.to_csv(M / "seed_summary.csv", index=False, encoding="utf-8-sig")
d.to_csv(M / "deltas_raw.csv", index=False, encoding="utf-8-sig")

agg = (s.groupby(["task", "arch", "series"])
       .agg(auroc_mean=("auroc", "mean"), auroc_sd=("auroc", "std"),
            auprc_mean=("auprc", "mean"), auprc_sd=("auprc", "std"),
            sens_mean=("sensitivity_at_90spec", "mean"),
            brier_mean=("brier", "mean"), n=("n", "first"))
       .reset_index())
agg.to_csv(M / "seed_aggregate.csv", index=False, encoding="utf-8-sig")

# 每比较的合并汇总（跨 seed 取均值；CI 取最保守包络）
ds = []
for (task, arch, comp), grp in d.groupby(["task", "arch", "comparison"]):
    row = {"task": task, "arch": arch, "comparison": comp}
    for m in METRICS:
        sub = grp[grp.metric == m]
        if sub.empty:
            continue
        row[f"{m}_delta"] = float(sub.delta.mean())
        row[f"{m}_ci_low"] = float(sub.ci_low.min())
        row[f"{m}_ci_high"] = float(sub.ci_high.max())
        row[f"{m}_p_max"] = float(sub.p_value.max())
        row[f"{m}_p_str"] = format_p(float(sub.p_value.max()), N_BOOT)
    ds.append(row)
ds = pd.DataFrame(ds)
ds.to_csv(R / "phase2_dprime_feature_ablation.csv", index=False, encoding="utf-8-sig")
ds.to_csv(M / "delta_summary.csv", index=False, encoding="utf-8-sig")

# bootstrap CI 表（每 seed 的每组指标）
boot_rows = []
for task in exp["labels"]:
    for arch in ("resnet", "tcn"):
        for item in series_store.get(f"{task}|{arch}", []):
            for k, bt in item["boot"].items():
                for m in METRICS:
                    v = np.asarray(bt[m])
                    if len(v) < 10:
                        continue
                    boot_rows.append({"task": task, "arch": arch, "seed": item["seed"],
                                      "series": k, "metric": m,
                                      "point": float(item["point"][k][m]),
                                      "ci_low": float(np.percentile(v, 2.5)),
                                      "ci_high": float(np.percentile(v, 97.5)),
                                      "n_boot": int(len(v))})
pd.DataFrame(boot_rows).to_csv(R / "phase2_dprime_bootstrap.csv", index=False, encoding="utf-8-sig")

# G4：vs max(C-only, C-original)（按跨 seed 均值选较强基线）
g4 = {}
for task in exp["labels"]:
    for arch in ("resnet", "tcn"):
        a = float(agg[(agg.task == task) & (agg.arch == arch) &
                      (agg.series == "C-only")]["auroc_mean"].iloc[0])
        co = float(agg[(agg.task == task) & (agg.arch == arch) &
                       (agg.series == "C-original")]["auroc_mean"].iloc[0])
        ref = "C-only" if a >= co else "C-original"
        comp = f"C+A+B - {ref}"
        row = ds[(ds.task == task) & (ds.arch == arch) & (ds.comparison == comp)]
        if row.empty:
            continue
        r = row.iloc[0]
        passed = bool(r.auroc_delta >= 0.01 and r.auroc_ci_low > 0)
        g4[f"{task}|{arch}"] = {"reference": ref, "ref_auroc": max(a, co),
                                "delta": float(r.auroc_delta),
                                "ci": [float(r.auroc_ci_low), float(r.auroc_ci_high)],
                                "p": r.auroc_p_str, "pass": passed}
primary = g4.get("MI|resnet", {"pass": False})
res = {"g4": g4, "primary_g4_pass": bool(primary.get("pass", False)),
       "n_boot": N_BOOT, "p_resolution": 2.0 / N_BOOT,
       "aggregate": agg.to_dict(orient="records")}
dump_json(res, R / "phase2_dprime_result.json")

print(agg.pivot_table(index=["task", "arch"], columns="series", values="auroc_mean").round(4).to_string())
print(ds[ds.comparison.str.startswith("C+A+B")][
    ["task", "arch", "comparison", "auroc_delta", "auroc_ci_low", "auroc_ci_high", "auroc_p_str"]
].round(4).to_string(index=False))
print("G4:", json.dumps(g4, ensure_ascii=False))
