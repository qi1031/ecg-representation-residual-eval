# -*- coding: utf-8 -*-
"""防泄漏建模管线：缺失填充、缩尾、标准化、模型、内层超参选择。

所有 fit 只允许在训练折数据上调用；transform 可作用于验证折。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

from src.evaluation.metrics import safe_auc


@dataclass
class Preprocessor:
    winsor: Tuple[float, float] = (0.001, 0.999)
    median_: np.ndarray | None = None
    lo_: np.ndarray | None = None
    hi_: np.ndarray | None = None
    mean_: np.ndarray | None = None
    std_: np.ndarray | None = None
    n_features_in_: int = 0
    fitted_on_n_: int = 0

    def fit(self, X: np.ndarray) -> "Preprocessor":
        X = np.asarray(X, dtype=np.float64)
        self.n_features_in_ = X.shape[1]
        self.fitted_on_n_ = X.shape[0]
        self.median_ = np.nanmedian(X, axis=0)
        self.median_ = np.where(np.isfinite(self.median_), self.median_, 0.0)
        Xf = np.where(np.isnan(X), self.median_, X)
        self.lo_ = np.quantile(Xf, self.winsor[0], axis=0)
        self.hi_ = np.quantile(Xf, self.winsor[1], axis=0)
        Xc = np.clip(Xf, self.lo_, self.hi_)
        self.mean_ = Xc.mean(axis=0)
        std = Xc.std(axis=0)
        self.std_ = np.where(std > 1e-12, std, 1.0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.median_ is None:
            raise RuntimeError("Preprocessor 未 fit")
        X = np.asarray(X, dtype=np.float64)
        X = np.where(np.isnan(X), self.median_, X)
        X = np.clip(X, self.lo_, self.hi_)
        return (X - self.mean_) / self.std_


def make_model(name: str, params: dict, seed: int = 0):
    if name == "logreg":
        return LogisticRegression(penalty="l2", C=params["C"], solver="lbfgs",
                                  max_iter=2000, class_weight="balanced", random_state=seed)
    if name == "hgb":
        return HistGradientBoostingClassifier(
            max_leaf_nodes=params["max_leaf_nodes"], learning_rate=params["learning_rate"],
            max_iter=params["max_iter"], early_stopping=False, random_state=seed)
    raise ValueError(name)


def param_grid(name: str, cfg: dict) -> List[dict]:
    if name == "logreg":
        return [{"C": c} for c in cfg["Cs"]]
    if name == "hgb":
        return [{"max_leaf_nodes": a, "learning_rate": b, "max_iter": cfg["max_iter"]}
                for a in cfg["max_leaf_nodes"] for b in cfg["learning_rate"]]
    raise ValueError(name)


def inner_select(X: np.ndarray, y: np.ndarray, groups: np.ndarray, model_name: str,
                 grid: List[dict], n_splits: int = 3, seed: int = 0) -> dict:
    """内层 patient-grouped CV，用 AUROC 选超参；返回最优参数。"""
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = list(sgkf.split(np.zeros(len(y)), y, groups))
    best, best_score = grid[0], -np.inf
    for params in grid:
        scores = []
        for tr, va in splits:
            pp = Preprocessor().fit(X[tr])
            m = make_model(model_name, params, seed)
            m.fit(pp.transform(X[tr]), y[tr])
            p = m.predict_proba(pp.transform(X[va]))[:, 1]
            scores.append(safe_auc(y[va], p))
        s = float(np.nanmean(scores))
        if s > best_score:
            best, best_score = params, s
    return best
