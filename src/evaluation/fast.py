# -*- coding: utf-8 -*-
"""快速指标与配对 bootstrap（Phase 2 复用）。"""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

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
        out["sensitivity_at_90spec"] = float(pred[y == 1].mean())
    return out


def paired_bootstrap(y: np.ndarray, preds: dict, thr: dict, groups: np.ndarray,
                     n_boot: int = 1000, seed: int = 0):
    """返回 (metrics_per_series, bootstrap_values)。同一重采样下所有序列配对。"""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    idx_by = {u: np.where(groups == u)[0] for u in uniq}
    names = list(preds)
    boot = {k: {m: [] for m in METRICS} for k in names}
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by[u] for u in pick])
        yy = y[idx]
        if yy.sum() == 0 or yy.sum() == len(yy):
            continue
        for k in names:
            mm = fast_metrics(yy, preds[k][idx], thr[k][idx])
            for m, v in mm.items():
                if np.isfinite(v):
                    boot[k][m].append(v)
    point = {k: fast_metrics(y, preds[k], thr[k]) for k in names}
    return point, boot
