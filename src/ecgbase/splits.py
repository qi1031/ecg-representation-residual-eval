# -*- coding: utf-8 -*-
"""患者级划分与交叉验证折构造。

来源：``load_ptbxl_metadata/assign_split`` 改编自原项目 ``datasets/splits.py``
（2026-11-03，136 行）；新增 ``patient_grouped_folds``（StratifiedGroupKFold）。
约束：同一 patient_id 的全部记录必须落在同一折；禁止记录级随机划分。
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

SPLIT_TRAIN, SPLIT_VAL, SPLIT_TEST = "train", "val", "test"


def load_ptbxl_metadata(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col="ecg_id")
    required = {"patient_id", "strat_fold", "filename_lr", "filename_hr", "age", "sex"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"元数据缺少列: {sorted(missing)}")
    df["patient_id"] = df["patient_id"].astype("Int64")
    df["strat_fold"] = df["strat_fold"].astype(int)
    return df


def assign_split(df: pd.DataFrame, train_folds: Iterable[int], val_folds: Iterable[int],
                 test_folds: Iterable[int]) -> pd.DataFrame:
    train_folds, val_folds, test_folds = set(train_folds), set(val_folds), set(test_folds)
    if train_folds & val_folds or train_folds & test_folds or val_folds & test_folds:
        raise ValueError("fold 集合存在交集")
    if set(df["strat_fold"].unique()) - (train_folds | val_folds | test_folds):
        raise ValueError("存在未分配的 fold")

    def _map(f: int) -> str:
        if f in train_folds:
            return SPLIT_TRAIN
        if f in val_folds:
            return SPLIT_VAL
        return SPLIT_TEST

    out = df.copy()
    out["split"] = out["strat_fold"].map(_map)
    return out


def assert_patient_isolation(df: pd.DataFrame, fold_col: str = "cv_fold") -> None:
    n = df.groupby("patient_id")[fold_col].nunique()
    bad = n[n > 1]
    if len(bad):
        raise AssertionError(f"{len(bad)} 名患者跨折，划分存在泄漏")


def patient_grouped_folds(y: np.ndarray, groups: np.ndarray, n_splits: int = 5,
                          seed: int = 20251019) -> List[tuple[np.ndarray, np.ndarray]]:
    """StratifiedGroupKFold；若失败则回退 GroupKFold 并记录原因。"""
    y = np.asarray(y).astype(int)
    groups = np.asarray(groups)
    try:
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        folds = [(tr, va) for tr, va in sgkf.split(np.zeros(len(y)), y, groups)]
        _check_folds(folds, y, groups)
        return folds
    except Exception as exc:  # pragma: no cover - 仅在小样本/极端分布时触发
        from sklearn.model_selection import GroupKFold
        gkf = GroupKFold(n_splits=n_splits)
        folds = [(tr, va) for tr, va in gkf.split(np.zeros(len(y)), y, groups)]
        _check_folds(folds, y, groups)
        print(f"[warn] StratifiedGroupKFold 失败({exc})，回退 GroupKFold")
        return folds


def _check_folds(folds, y, groups) -> None:
    for i, (tr, va) in enumerate(folds):
        if set(groups[tr]) & set(groups[va]):
            raise AssertionError(f"fold {i} 患者重叠")
        if len(np.unique(y[va])) < 2:
            raise AssertionError(f"fold {i} 验证集只有单一类别")


def fold_summary(df: pd.DataFrame, folds, label_col: str) -> List[Dict]:
    """每折的患者数、记录数、阳性/阴性、其他标签共现。"""
    rows = []
    for i, (tr, va) in enumerate(folds):
        sub = df.iloc[va]
        row = {
            "fold": i,
            "n_patients": int(sub["patient_id"].nunique()),
            "n_records": int(len(sub)),
            "n_positive": int(sub[label_col].sum()),
            "n_negative": int(len(sub) - sub[label_col].sum()),
            "n_train_patients": int(df.iloc[tr]["patient_id"].nunique()),
            "n_train_records": int(len(tr)),
        }
        for other in ("MI", "CD", "STTC", "HYP"):
            if other in sub.columns:
                row[f"co_{other}"] = int(sub[other].sum())
        rows.append(row)
    return rows
