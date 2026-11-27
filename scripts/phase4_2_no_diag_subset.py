# -*- coding: utf-8 -*-
"""Phase 4.2 任务2：40 条 no_diag 的子集分析（仅用已有预测与元数据）。"""
from __future__ import annotations

import ast
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from src.ecgbase.config import dump_json, load_project_config  # noqa: E402

cfg = load_project_config()
P3 = ROOT / "outputs/phase3_final_test"
labels = pd.read_parquet(cfg.data_root / "labels.parquet")
db = pd.read_csv(cfg.ptbxl_root / "ptbxl_database.csv", index_col="ecg_id")
st = pd.read_csv(cfg.ptbxl_root / "scp_statements.csv", index_col=0)
form_codes = set(st.index[st["form"].fillna(0) == 1])
rhythm_codes = set(st.index[st["rhythm"].fillna(0) == 1])

pred = pd.read_csv(P3 / "predictions/fold10_predictions.csv")
test = labels[labels.is_test10 == 1]
nd_ids = set(test.index[test.has_diagnostic == 0])
print("no_diag in test:", len(nd_ids))

rows, annotation = [], []
for task in ("MI", "CD"):
    for model in ("A+B-hgb", "C-original-resnet", "C-original-tcn",
                  "C-only-resnet", "C+A+B-resnet"):
        d = pred[(pred.task == task) & (pred.model == model)]
        piv = d.pivot_table(index="ecg_id", columns="seed", values="prob")
        thr = d.pivot_table(index="ecg_id", columns="seed", values="threshold")
        ids = piv.index
        p = piv.mean(axis=1).to_numpy()
        t = thr.mean(axis=1).to_numpy()
        y = labels.loc[ids, task].to_numpy().astype(int)
        nd = np.array([i in nd_ids for i in ids])
        pos = y == 1
        neg = (y == 0) & ~nd
        nd_mask = nd

        def q(a):
            return (float(np.median(a)), float(np.percentile(a, 25)), float(np.percentile(a, 75)))

        med_nd, q1_nd, q3_nd = q(p[nd_mask])
        med_neg, q1_neg, q3_neg = q(p[neg])
        pct_rank = float((p[neg] < med_nd).mean() * 100)
        auc_pos_nd = float(roc_auc_score(np.r_[np.ones(pos.sum()), np.zeros(nd.sum())],
                                         np.r_[p[pos], p[nd]]))
        flagged = float((p[nd_mask] >= t[nd_mask]).mean())
        rows.append({
            "task": task, "model": model,
            "n_pos": int(pos.sum()), "n_other_neg": int(neg.sum()), "n_no_diag": int(nd.sum()),
            "no_diag_median": round(med_nd, 4), "no_diag_IQR_low": round(q1_nd, 4),
            "no_diag_IQR_high": round(q3_nd, 4),
            "other_neg_median": round(med_neg, 4), "other_neg_IQR_low": round(q1_neg, 4),
            "other_neg_IQR_high": round(q3_neg, 4),
            "no_diag_median_percentile_in_neg": round(pct_rank, 1),
            "AUROC_pos_vs_no_diag": round(auc_pos_nd, 4),
            "frac_no_diag_flagged_positive": round(flagged, 3),
        })

    # 标注对比（与任务无关，仅执行一次）
    if task == "MI":
        sub = db.loc[list(test.index)]
        sub = sub.assign(no_diag=[i in nd_ids for i in sub.index])
        for grp, g in sub.groupby("no_diag"):
            codes = Counter()
            n_form = n_rhythm = 0
            for c in g["scp_codes"]:
                d_ = ast.literal_eval(c) if isinstance(c, str) else {}
                if any(k in form_codes for k in d_):
                    n_form += 1
                if any(k in rhythm_codes for k in d_):
                    n_rhythm += 1
                codes.update(d_.keys())
            quality = {}
            for col in ("baseline_drift", "static_noise", "burst_noise", "electrodes_problems",
                        "extra_beats", "pacemaker"):
                quality[col] = int(g[col].notna().sum())
            annotation.append({
                "group": "no_diag" if grp else "diagnostic",
                "n": int(len(g)), "n_form_code": n_form, "n_rhythm_code": n_rhythm,
                "age_median": float(g["age"].median()),
                "pct_male": round(float((g["sex"] == 1).mean() * 100), 1),
                "quality_flag_nonnull": quality,
                "top_codes": dict(codes.most_common(8)),
            })

df = pd.DataFrame(rows)
df.to_csv(ROOT / "reports" / "phase4_2_no_diag_subset.csv", index=False, encoding="utf-8-sig")
dump_json({"n_no_diag": len(nd_ids), "scores": rows, "annotation": annotation},
          ROOT / "reports" / "phase4_2_no_diag_subset.json")
print(df.to_string(index=False))
print("\n--- annotations ---")
for a in annotation:
    print(json.dumps(a, ensure_ascii=False)[:500])
