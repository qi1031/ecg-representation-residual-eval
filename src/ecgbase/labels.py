# -*- coding: utf-8 -*-
"""PTB-XL 标签构建（与 Phase 0 审计定义完全一致）。

Phase 0 定义（``reports/phase0_label_audit.md`` §2）：
- 诊断性编码：``scp_statements.diagnostic == 1``，共 44 个；
- 超类：``diagnostic_class`` ∈ {NORM, MI, STTC, CD, HYP}；
- MI_binary = 记录含任一 ``diagnostic_class == "MI"`` 的编码；
- CD_binary = 记录含任一 ``diagnostic_class == "CD"`` 的编码；
- 多标签：一条记录可同时为 MI=1 与 CD=1，不做互斥合并；
- 411 条无诊断编码的记录：保留在表中，MI/CD 均为 0，但在 MVE 中**排除**（Phase 0 规定）。

本文件不重新定义标签；若数量与 Phase 0 不一致，脚本必须报错而不是静默继续。
"""
from __future__ import annotations

import ast
from pathlib import Path
from typing import Dict

import pandas as pd

SUPERCLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]


def load_scp_statements(path: str | Path) -> pd.DataFrame:
    st = pd.read_csv(path, index_col=0)
    for c in ("diagnostic", "form", "rhythm"):
        if c in st.columns:
            st[c] = st[c].fillna(0).astype(float)
    return st


def build_label_table(db: pd.DataFrame, st: pd.DataFrame) -> pd.DataFrame:
    """返回带 MI/CD/STTC/HYP/NORM 与 has_diagnostic 列的记录表。"""
    db = db.copy()
    db["scp_codes"] = db["scp_codes"].apply(
        lambda s: ast.literal_eval(s) if isinstance(s, str) else dict(s))
    diag_codes = set(st.index[st["diagnostic"] == 1])
    class_map = st["diagnostic_class"].dropna().to_dict()

    out = pd.DataFrame(index=db.index)
    out["patient_id"] = db["patient_id"]
    out["strat_fold"] = db["strat_fold"]
    out["age"] = db["age"]
    out["sex"] = db["sex"]
    for cls in SUPERCLASSES:
        out[cls] = db["scp_codes"].apply(
            lambda d: int(any(class_map.get(k) == cls for k in d if k in diag_codes)))
    out["has_diagnostic"] = db["scp_codes"].apply(
        lambda d: int(any(k in diag_codes for k in d)))
    out["n_codes"] = db["scp_codes"].apply(len)
    return out


def expected_counts() -> Dict[str, int]:
    """Phase 0 审计得到的全库计数（用于核对，不允许静默修改）。"""
    return {"NORM": 9514, "MI": 5469, "STTC": 5235, "CD": 4898, "HYP": 2649,
            "has_diagnostic_0": 411}


def verify_counts(labels: pd.DataFrame, tol: int = 0) -> Dict[str, int]:
    got = {k: int(labels[k].sum()) for k in SUPERCLASSES}
    got["has_diagnostic_0"] = int((labels["has_diagnostic"] == 0).sum())
    exp = expected_counts()
    bad = {k: (exp[k], got[k]) for k in exp if abs(exp[k] - got[k]) > tol}
    if bad:
        raise AssertionError(f"标签数量与 Phase 0 不一致 (expected, got): {bad}")
    return got
