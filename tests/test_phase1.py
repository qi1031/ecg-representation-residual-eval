# -*- coding: utf-8 -*-
"""Phase 1 管线自动化测试（12 项，对应任务书第十一节）。

运行：pytest tests/test_phase1.py -v
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ecgbase.config import load_experiment_config, load_project_config  # noqa: E402
from src.ecgbase.io import (CANONICAL_LEADS, leads_match_canonical,  # noqa: E402
                            read_ptbxl_record)
from src.ecgbase.preprocess import bandpass, resample_to_target  # noqa: E402
from src.ecgbase import labels as lab  # noqa: E402
from src.ecgbase.splits import assert_patient_isolation, patient_grouped_folds  # noqa: E402
from src.experiments.pipeline import Preprocessor  # noqa: E402
from src.features.spec import A_SPEC, B_SPEC  # noqa: E402

CFG = load_project_config()
EXP = load_experiment_config()
META = pd.read_csv(CFG.ptbxl_root / "ptbxl_database.csv", index_col="ecg_id")


@pytest.fixture(scope="module")
def record():
    eid = int(META.index[0])
    return eid, read_ptbxl_record(CFG.ptbxl_root / (META.loc[eid, "filename_hr"] + ".hea"))


# 1. 数据读取
def test_read_record(record):
    eid, rec = record
    assert rec.signal.shape == (5000, 12)
    assert rec.fs == 500.0
    assert rec.header.n_sig == 12
    assert np.isfinite(rec.signal).all()
    assert rec.raw.dtype == np.int16


# 2. 500→250 重采样
def test_resample(record):
    _, rec = record
    y = resample_to_target(rec.signal, 500, 250)
    assert y.shape == (2500, 12)
    assert y.dtype == np.float32
    assert abs(float(y.std()) - float(rec.signal.std())) / float(rec.signal.std()) < 0.10


# 3. 导联顺序
def test_lead_order(record):
    _, rec = record
    assert leads_match_canonical(rec.header.lead_names)
    assert tuple(CANONICAL_LEADS) == ("I", "II", "III", "aVR", "aVL", "aVF",
                                      "V1", "V2", "V3", "V4", "V5", "V6")


# 4. 量纲与幅值
def test_units_and_amplitude(record):
    _, rec = record
    y = resample_to_target(rec.signal, 500, 250)
    assert 0.005 < float(np.std(y)) < 3.0        # mV 量级
    assert float(np.max(np.abs(y))) < 50.0
    filt = bandpass(y, 250, 0.5, 40.0)
    assert np.isfinite(filt).all()


# 5. 特征维度
def test_feature_dimensions():
    fa = pd.read_parquet(CFG.data_root / "features_A.parquet")
    fb = pd.read_parquet(CFG.data_root / "features_B.parquet")
    assert fa.shape[1] == len(A_SPEC) and 30 <= len(A_SPEC) <= 40
    assert fb.shape[1] == len(B_SPEC) == 24
    assert list(fa.columns) == [n for n, *_ in A_SPEC]
    assert list(fb.columns) == [n for n, *_ in B_SPEC]


# 6. 特征非有限值
def test_feature_finite_rate():
    fa = pd.read_parquet(CFG.data_root / "features_A.parquet")
    fb = pd.read_parquet(CFG.data_root / "features_B.parquet")
    assert (fa.notna().mean() > 0.90).all(), (fa.notna().mean() < 0.90).to_dict()
    assert (fb.notna().mean() > 0.99).all()
    # 不允许整列为常数或全缺失
    assert (fa.nunique() > 2).all()
    assert (fb.nunique() > 2).all()


# 7. 标签构造
def test_label_counts():
    db = pd.read_csv(CFG.ptbxl_root / "ptbxl_database.csv", index_col="ecg_id")
    st = lab.load_scp_statements(CFG.ptbxl_root / "scp_statements.csv")
    labels = lab.build_label_table(db, st)
    got = lab.verify_counts(labels)
    assert got["MI"] == 5469 and got["CD"] == 4898
    assert got["has_diagnostic_0"] == 411


# 8. 多标签共现
def test_multilabel_coexistence():
    labels = pd.read_parquet(CFG.data_root / "labels.parquet")
    both = int(((labels["MI"] == 1) & (labels["CD"] == 1)).sum())
    assert both > 1000, both
    multi = int((labels[["MI", "CD", "STTC", "HYP"]].sum(axis=1) >= 2).sum())
    assert multi > 4000, multi


# 9. 患者隔离
@pytest.mark.parametrize("task", ["MI", "CD"])
def test_patient_isolation(task):
    for seed in EXP["evaluation"]["seeds"]:
        df = pd.read_csv(CFG.data_root / f"folds_{task}_seed{seed}.csv", index_col=0)
        assert_patient_isolation(df)
        assert df["cv_fold"].nunique() == EXP["data"]["cv_folds"]


# 10. 交叉验证重复性
def test_cv_reproducibility():
    labels = pd.read_parquet(CFG.data_root / "labels.parquet")
    pool = labels[(labels["in_cv_pool"] == 1) & (labels["has_diagnostic"] == 1)]
    y = pool["MI"].to_numpy()
    g = pool["patient_id"].to_numpy()
    f1 = patient_grouped_folds(y, g, 5, 20251019)
    f2 = patient_grouped_folds(y, g, 5, 20251019)
    for (a, b), (c, d) in zip(f1, f2):
        assert np.array_equal(a, c) and np.array_equal(b, d)


# 11. 训练/验证预处理隔离
def test_preprocessing_isolation():
    rng = np.random.default_rng(0)
    Xtr = rng.normal(size=(200, 5))
    Xva = rng.normal(size=(50, 5))
    pp = Preprocessor().fit(Xtr)
    mean_before = pp.mean_.copy()
    _ = pp.transform(Xva * 10 + 5)      # 验证折大幅改变
    assert np.allclose(pp.mean_, mean_before), "验证折影响了训练折统计量"
    assert np.allclose(pp.transform(Xtr).mean(axis=0), 0.0, atol=1e-8)


# 12. fold 10 冻结
def test_fold10_frozen():
    assert EXP["data"]["fold_test"] == 10
    labels = pd.read_parquet(CFG.data_root / "labels.parquet")
    fa = pd.read_parquet(CFG.data_root / "features_A.parquet")
    fold10 = set(labels.index[labels["is_test10"] == 1])
    assert len(fold10) == 2198
    assert len(fold10 & set(fa.index)) == 0, "fold 10 记录进入了特征表"
    # 运行清单也必须声明未使用 fold10
    man = CFG.output_root / "metrics" / "experiment_manifest.json"
    if man.exists():
        import json
        assert json.loads(man.read_text(encoding="utf-8"))["fold10_used"] is False
