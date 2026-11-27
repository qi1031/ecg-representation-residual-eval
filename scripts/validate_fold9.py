# -*- coding: utf-8 -*-
"""阶段 7b：fold 9 一次性独立验证（在协议冻结、主结果产出后执行）。

每个 (任务, 特征组, 模型)：在 folds 1–8 上做内层 3 折选超参 → 全量拟合 → 预测 fold 9。
阈值同样只在 folds 1–8 上确定。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.ecgbase.config import dump_json, load_experiment_config, load_project_config  # noqa: E402
from src.evaluation.metrics import binary_metrics, threshold_at_specificity  # noqa: E402
from src.experiments.pipeline import (Preprocessor, inner_select, make_model,  # noqa: E402
                                      param_grid)


def main() -> int:
    cfg = load_project_config()
    exp = load_experiment_config()
    labels = pd.read_parquet(cfg.data_root / "labels.parquet")
    fa = pd.read_parquet(cfg.data_root / "features_A.parquet")
    fb = pd.read_parquet(cfg.data_root / "features_B.parquet")

    pool = labels[(labels["in_cv_pool"] == 1) & (labels["has_diagnostic"] == 1)]
    val = labels[(labels["is_val9"] == 1) & (labels["has_diagnostic"] == 1)]
    base = pd.DataFrame({"age": labels["age"].where(labels["age"] <= 100),
                         "sex": labels["sex"].astype(float)}, index=labels.index)
    groups = {"baseline": base, "A": fa, "B": fb, "A+B": pd.concat([fa, fb], axis=1)}

    rows, pred_rows = [], []
    for task in exp["labels"]:
        y_tr = pool[task].to_numpy().astype(int)
        g_tr = pool["patient_id"].to_numpy()
        y_va = val[task].to_numpy().astype(int)
        for group in exp["groups"]:
            Xtr = groups[group].loc[pool.index].to_numpy(dtype=np.float64)
            Xva = groups[group].loc[val.index].to_numpy(dtype=np.float64)
            for model_name in ("logreg", "hgb"):
                grid = param_grid(model_name, exp["models"][model_name])
                params = inner_select(Xtr, y_tr, g_tr, model_name, grid,
                                      n_splits=exp["data"]["inner_cv_folds"],
                                      seed=int(exp["evaluation"]["seeds"][0]) + 1)
                pp = Preprocessor().fit(Xtr)
                m = make_model(model_name, params, int(exp["evaluation"]["seeds"][0]))
                m.fit(pp.transform(Xtr), y_tr)
                p_tr = m.predict_proba(pp.transform(Xtr))[:, 1]
                thr = threshold_at_specificity(y_tr, p_tr, exp["evaluation"]["target_specificity"])
                p_va = m.predict_proba(pp.transform(Xva))[:, 1]
                met = binary_metrics(y_va, p_va, thr)
                rows.append({"task": task, "group": group, "model": model_name,
                             "params": json.dumps(params), "threshold": thr,
                             "n_val": int(len(y_va)), "n_pos": int(y_va.sum()), **met})
                for eid, p in zip(val.index, p_va):
                    pred_rows.append({"task": task, "group": group, "model": model_name,
                                      "ecg_id": int(eid), "y": int(val.loc[eid, task]),
                                      "prob": float(p), "threshold": float(thr)})
                print(f"[fold9 {task:3s} {group:8s} {model_name:6s}] auroc={met['auroc']:.4f} "
                      f"auprc={met['auprc']:.4f}", flush=True)

    out = cfg.output_root
    df = pd.DataFrame(rows)
    df.to_csv(out / "metrics" / "fold9_validation.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(pred_rows).to_csv(out / "predictions" / "fold9_predictions.csv",
                                   index=False, encoding="utf-8-sig")
    dump_json({"n_val_records": int(len(val)), "n_val_patients": int(val["patient_id"].nunique()),
               "note": "fold 9 只评估一次；超参与阈值均由 folds 1-8 决定"},
              out / "metrics" / "fold9_manifest.json")
    print(df[["task", "group", "model", "auroc", "auprc"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
