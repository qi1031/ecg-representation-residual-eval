# -*- coding: utf-8 -*-
"""分类评价指标与患者级 cluster bootstrap。"""
from __future__ import annotations

from typing import Dict, Iterable, List

import numpy as np
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             roc_auc_score, roc_curve)


def safe_auc(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y).astype(int)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, p))


def format_p(p: float, n_boot: int) -> str:
    """按 bootstrap 分辨率报告经验 p 值：p==0 时写 p < 2/n_boot。"""
    if p is None or not np.isfinite(p):
        return "NA"
    res = 2.0 / max(n_boot, 1)
    if p <= 0:
        return f"p < {res:.3f}"
    return f"p = {p:.3f}"


def safe_ap(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y).astype(int)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(average_precision_score(y, p))


def threshold_at_specificity(y: np.ndarray, p: np.ndarray, target: float = 0.90) -> float:
    """在给定数据上取“满足 specificity >= target 的前提下灵敏度最高”的阈值。

    sklearn.roc_curve 的阈值按降序排列、fpr 升序，因此 spec=1-fpr 递减；
    满足 spec>=target 的区间是数组前缀，应取其中最后一个点（fpr 最大、灵敏度最高）。
    """
    fpr, tpr, thr = roc_curve(y, p)
    spec = 1.0 - fpr
    ok = np.where(spec >= target)[0]
    if len(ok) == 0:
        return float("nan")
    idx = int(ok[-1])
    return float(thr[idx])


def binary_metrics(y: np.ndarray, p: np.ndarray, thr: np.ndarray | float) -> Dict[str, float]:
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    thr = np.asarray(thr, dtype=float)
    pred = (p >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    sens = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    return {
        "auroc": safe_auc(y, p),
        "auprc": safe_ap(y, p),
        "sensitivity_at_90spec": float(sens),
        "specificity": float(spec),
        "brier": float(brier_score_loss(y, p)) if len(np.unique(y)) > 1 else float("nan"),
    }


def cluster_bootstrap(y: np.ndarray, preds: Dict[str, np.ndarray], groups: np.ndarray,
                      thresholds: Dict[str, np.ndarray], n_boot: int = 1000,
                      seed: int = 20251019) -> Dict[str, Dict[str, List[float]]]:
    """按患者重采样；同一重采样下所有方法使用相同的患者集合（配对）。"""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    idx_by_group = {g: np.where(groups == g)[0] for g in uniq}
    names = list(preds)
    out = {n: {k: [] for k in ("auroc", "auprc", "sensitivity_at_90spec", "brier")} for n in names}
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by_group[g] for g in pick])
        yy = y[idx]
        if len(np.unique(yy)) < 2:
            continue
        for n in names:
            m = binary_metrics(yy, preds[n][idx], thresholds[n][idx])
            for k, v in m.items():
                if np.isfinite(v):
                    out[n][k].append(float(v))
    return out


def ci(values: Iterable[float], lo: float = 2.5, hi: float = 97.5) -> tuple[float, float]:
    v = np.asarray([x for x in values if np.isfinite(x)])
    if len(v) < 10:
        return (float("nan"), float("nan"))
    return (float(np.percentile(v, lo)), float(np.percentile(v, hi)))


def bootstrap_delta(y, preds, groups, thresholds, ref: str, cmp: str,
                    metric: str = "auroc", n_boot: int = 1000, seed: int = 20251019):
    """配对 bootstrap：Δ = metric(cmp) - metric(ref)。"""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    idx_by_group = {g: np.where(groups == g)[0] for g in uniq}
    deltas = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by_group[g] for g in pick])
        yy = y[idx]
        if len(np.unique(yy)) < 2:
            continue
        a = binary_metrics(yy, preds[ref][idx], thresholds[ref][idx])[metric]
        b = binary_metrics(yy, preds[cmp][idx], thresholds[cmp][idx])[metric]
        if np.isfinite(a) and np.isfinite(b):
            deltas.append(b - a)
    d = np.asarray(deltas)
    if len(d) < 10:
        return {"delta": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"),
                "p_value": float("nan"), "n_boot": int(len(d))}
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return {"delta": float(np.mean(d)), "ci_low": float(lo), "ci_high": float(hi),
            "p_value": float(min(1.0, p)), "n_boot": int(len(d))}
