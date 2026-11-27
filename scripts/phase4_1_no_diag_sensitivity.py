# -*- coding: utf-8 -*-
"""敏感性分析：从已有 fold 10 预测中排除 40 条无诊断编码记录，量化对指标的影响。

只读取既有预测，不重训、不重跑推理。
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
from src.evaluation.fast import fast_metrics  # noqa: E402

cfg = load_project_config()
P3 = ROOT / "outputs/phase3_final_test"
labels = pd.read_parquet(cfg.data_root / "labels.parquet")

pred = pd.read_csv(P3 / "predictions/fold10_predictions.csv")
no_diag = set(labels.index[(labels.is_test10 == 1) & (labels.has_diagnostic == 0)])

rows = []
for task in ("MI", "CD"):
    for model in ("A-hgb", "B-hgb", "A+B-hgb", "C-original-resnet", "C-original-tcn",
                  "C-only-resnet", "C-only-tcn", "C+A+B-resnet", "C+A+B-tcn"):
        d = pred[(pred.task == task) & (pred.model == model)]
        piv = d.pivot_table(index="ecg_id", columns="seed", values="prob")
        thr = d.pivot_table(index="ecg_id", columns="seed", values="threshold")
        ids = piv.index
        y = labels.loc[ids, task].to_numpy().astype(int)
        g = labels.loc[ids, "patient_id"].to_numpy()
        p = piv.mean(axis=1).to_numpy()
        t = thr.mean(axis=1).to_numpy()
        keep = np.array([i not in no_diag for i in ids])
        m_all = fast_metrics(y, p, t)
        m_keep = fast_metrics(y[keep], p[keep], t[keep])
        rows.append({"task": task, "model": model,
                     "n_all": int(len(y)), "n_excl": int(keep.sum()),
                     "AUROC_all": round(m_all["auroc"], 5),
                     "AUROC_excl": round(m_keep["auroc"], 5),
                     "dAUROC": round(m_keep["auroc"] - m_all["auroc"], 5),
                     "AUPRC_all": round(m_all["auprc"], 4),
                     "AUPRC_excl": round(m_keep["auprc"], 4),
                     "dAUPRC": round(m_keep["auprc"] - m_all["auprc"], 4),
                     "Sens_all": round(m_all["sensitivity_at_90spec"], 4),
                     "Sens_excl": round(m_keep["sensitivity_at_90spec"], 4)})

df = pd.DataFrame(rows)
df.to_csv(ROOT / "reports" / "phase4_1_no_diag_sensitivity.csv", index=False, encoding="utf-8-sig")
dump_json({"n_no_diag_in_test": len(no_diag), "max_abs_dAUROC": float(df.dAUROC.abs().max()),
           "rows": df.to_dict(orient="records")},
          ROOT / "reports" / "phase4_1_no_diag_sensitivity.json")
print(df.to_string(index=False))
print("max |dAUROC| =", float(df.dAUROC.abs().max()))
