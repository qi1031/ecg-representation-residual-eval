# -*- coding: utf-8 -*-
"""Phase 2（路线 C）自动化测试。

运行：pytest tests/test_phase2.py -v
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dl.models import TCN, ResNet1D, build_model  # noqa: E402
from src.dl.train import (ECGDataset, NormStats, group_inner_split,  # noqa: E402
                          lead_stats, predict, set_seed, train_one)
from src.ecgbase.config import load_project_config  # noqa: E402
from src.ecgbase.io import read_ptbxl_record  # noqa: E402
from src.ecgbase.preprocess import bandpass, resample_to_target  # noqa: E402

CFG = load_project_config()
EXP = yaml.safe_load((ROOT / "configs" / "phase2.yaml").read_text(encoding="utf-8"))
CACHE_PATH = CFG.data_root / "dl_signals.npy"
IDX = pd.read_parquet(CFG.data_root / "dl_index.parquet")
LABELS = pd.read_parquet(CFG.data_root / "labels.parquet")


@pytest.fixture(scope="module")
def cache():
    return np.load(CACHE_PATH, mmap_mode="r")


# 1. 缓存完整性
def test_cache_integrity(cache):
    assert cache.shape == (19601, 12, 2500)
    assert cache.dtype == np.float32
    assert np.isfinite(np.asarray(cache[:20])).all()
    assert np.isfinite(np.asarray(cache[-20:])).all()


# 2. 缓存与在线预处理一致（抽 1 条重算）
def test_cache_matches_pipeline(cache):
    eid = int(IDX.ecg_id.iloc[0])
    k = 0
    meta = pd.read_csv(CFG.ptbxl_root / "ptbxl_database.csv", index_col="ecg_id")
    rec = read_ptbxl_record(CFG.ptbxl_root / (meta.loc[eid, "filename_hr"] + ".hea"))
    sig = bandpass(resample_to_target(rec.signal, rec.fs, 250), 250, 0.5, 40.0)
    assert np.allclose(np.asarray(cache[k]), sig.T, atol=1e-5)


# 3. 模型前向与嵌入
@pytest.mark.parametrize("name", ["resnet", "tcn"])
def test_model_forward(name):
    m = build_model(name, EXP["models"][name])
    x = torch.randn(4, 12, 2500)
    m.eval()
    with torch.no_grad():
        out = m(x)
        emb = m.embed(x)
    assert out.shape == (4,)
    assert emb.ndim == 2 and emb.shape[0] == 4
    assert 0.04e6 < sum(p.numel() for p in m.parameters()) < 20e6


# 4. 初始化可复现
def test_init_determinism():
    set_seed(123)
    a = ResNet1D(64, (2, 2, 2, 2), 7, 0.1)
    set_seed(123)
    b = ResNet1D(64, (2, 2, 2, 2), 7, 0.1)
    set_seed(7)
    c = ResNet1D(64, (2, 2, 2, 2), 7, 0.1)
    pa = torch.cat([p.flatten() for p in a.parameters()])
    pb = torch.cat([p.flatten() for p in b.parameters()])
    pc = torch.cat([p.flatten() for p in c.parameters()])
    assert torch.allclose(pa, pb)
    assert not torch.allclose(pa, pc)


# 5. 归一化统计只来自训练子集
def test_lead_stats_subset(cache):
    idx = np.arange(200)
    st = lead_stats(cache, idx)
    x = np.asarray(cache[idx], dtype=np.float64)
    assert np.allclose(st.mean, x.mean(axis=(0, 2)), atol=1e-6)
    assert np.allclose(st.std, x.std(axis=(0, 2)), atol=1e-6)
    other = lead_stats(cache, np.arange(200, 400))
    assert not np.allclose(st.mean, other.mean)


# 6. 内层划分按患者且不重叠
def test_inner_split_patient_disjoint():
    labels = pd.read_csv(CFG.data_root / "folds_MI_seed20251019.csv", index_col=0)
    g = labels["patient_id"].to_numpy()
    y = labels["MI"].to_numpy()
    tr, va = group_inner_split(g, y, 0.15, 42)
    assert len(set(g[tr]) & set(g[va])) == 0
    assert 0.08 < len(va) / len(g) < 0.25


# 7. 与 Phase 1 折完全一致
@pytest.mark.parametrize("task", ["MI", "CD"])
@pytest.mark.parametrize("seed", EXP["seeds"])
def test_folds_match_phase1(task, seed):
    f = pd.read_csv(CFG.data_root / f"folds_{task}_seed{seed}.csv", index_col=0)
    expected = set(LABELS.index[(LABELS["has_diagnostic"] == 1) &
                                (LABELS["strat_fold"].isin(EXP["data"]["folds_train"]))])
    assert set(f.index) == expected
    assert f["cv_fold"].nunique() == 5
    assert (f.groupby("patient_id")["cv_fold"].nunique() == 1).all()


# 8. 小样本训练冒烟（1 epoch）
def test_training_smoke(cache):
    idx = np.arange(600)
    y = (np.arange(600) % 3 == 0).astype(int)
    tr, va = idx[:500], idx[500:]
    model, info = train_one(cache, tr, y[:500], va, y[500:], "tcn",
                            EXP["models"]["tcn"],
                            {**EXP["train"], "max_epochs": 1, "patience": 2,
                             "batch_size": 64, "num_workers": 0},
                            seed=0, device="cuda" if torch.cuda.is_available() else "cpu")
    assert len(info["history"]) == 1
    assert np.isfinite(info["history"][0]["train_loss"])
    st = NormStats(mean=np.zeros(12), std=np.ones(12))
    p = predict(model, torch.utils.data.DataLoader(ECGDataset(cache, va, y[500:], st),
                                                   batch_size=128))
    assert p.shape == (100,) and np.all((p >= 0) & (p <= 1))


# 9. fold 10 冻结
def test_fold10_frozen():
    fold10 = set(LABELS.index[LABELS["is_test10"] == 1])
    assert len(fold10) == 2198
    assert len(fold10 & set(IDX.ecg_id)) == 0
    assert EXP["data"]["fold_test"] == 10


# 10. GPU 可用性
def test_gpu_available():
    if torch.cuda.is_available():
        x = torch.randn(2, 12, 2500, device="cuda")
        m = build_model("tcn", EXP["models"]["tcn"]).cuda()
        m.eval()
        with torch.no_grad():
            assert m(x).shape == (2,)
        assert torch.cuda.get_device_properties(0).total_memory > 4 * 1024 ** 3
