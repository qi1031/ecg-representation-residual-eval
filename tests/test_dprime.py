# -*- coding: utf-8 -*-
"""D′ 训练前测试（与预注册 §9 清单对应）。"""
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

from src.dl.models import build_model  # noqa: E402
from src.dl.train import group_inner_split  # noqa: E402
from src.dprime.core import (RAW_MV, FusionHead, build_matrix, embed_records,  # noqa: E402
                             fit_head_fixed, predict_head, set_determinism,
                             train_backbone, train_head)
from src.ecgbase.config import load_project_config  # noqa: E402
from src.evaluation.metrics import format_p  # noqa: E402

CFG = load_project_config()
EXP = yaml.safe_load((ROOT / "configs" / "phase2.yaml").read_text(encoding="utf-8"))
A = pd.read_parquet(CFG.data_root / "features_A.parquet")
B = pd.read_parquet(CFG.data_root / "features_B.parquet")
LAB = pd.read_parquet(CFG.data_root / "labels.parquet")


@pytest.fixture(scope="module")
def cache():
    return np.load(CFG.data_root / "dl_signals.npy", mmap_mode="r")


# 1. embedding 维度
def test_embed_dims():
    x = torch.randn(2, 12, 2500)
    assert build_model("resnet", EXP["models"]["resnet"]).eval().embed(x).shape[1] == 256
    assert build_model("tcn", EXP["models"]["tcn"]).eval().embed(x).shape[1] == 64


# 2. 融合维度表
@pytest.mark.parametrize("arch,dims", [
    ("resnet", {"C-only": 256, "C+A": 294, "C+B": 280, "C+A+B": 318}),
    ("tcn", {"C-only": 64, "C+A": 102, "C+B": 88, "C+A+B": 126}),
])
def test_fusion_dims(arch, dims):
    ids = A.index[:20].to_numpy()
    emb = np.zeros((20, 256 if arch == "resnet" else 64), dtype=np.float32)
    for g, d in dims.items():
        X, _ = build_matrix(emb, ids, A, B, g)
        assert X.shape == (20, d), (g, X.shape, d)


# 3. A_raw 保留 mV 量纲
def test_raw_mv_path():
    ids = A.index[:10].to_numpy()
    emb = np.zeros((10, 256), dtype=np.float32)
    X, state = build_matrix(emb, ids, A, B, "C+A+B")
    raw = X[:, -4:]
    expected = A.loc[ids, RAW_MV].to_numpy(dtype=np.float64) / 5.0
    expected = np.where(np.isnan(expected), np.nanmedian(A.loc[ids, RAW_MV].to_numpy(float), axis=0) / 5.0, expected)
    assert np.allclose(raw, expected, atol=1e-6)
    assert np.nanmax(np.abs(raw)) < 2.0          # mV/5 量级，未被 z-score


# 4. A/B 预处理只 fit 在训练子集
def test_feature_preprocess_isolation():
    tr = A.index[:200].to_numpy()
    va = A.index[200:260].to_numpy()
    emb_tr = np.zeros((200, 256), dtype=np.float32)
    emb_va = np.zeros((60, 256), dtype=np.float32)
    Xtr, state = build_matrix(emb_tr, tr, A, B, "C+A+B")
    mean_before = state["A"].mean_.copy()
    _ = build_matrix(emb_va, va, A, B, "C+A+B", pre=state)
    assert np.allclose(state["A"].mean_, mean_before)


# 5. 冻结 backbone 在 head 训练中不变
def test_frozen_backbone(cache):
    idx = np.arange(400)
    y = (np.arange(400) % 3 == 0).astype(int)
    model, _ = train_backbone(cache, idx[:300], y[:300], idx[300:], y[300:], "resnet",
                              EXP["models"]["resnet"],
                              {**EXP["train"], "max_epochs": 1, "patience": 2},
                              seed=1, device="cuda", deterministic=True)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    stats_ids = idx[300:]
    from src.dl.train import NormStats
    st = NormStats(mean=np.zeros(12), std=np.ones(12))
    e1 = embed_records(model, cache, stats_ids, st, "cuda")
    e2 = embed_records(model, cache, stats_ids, st, "cuda")
    assert np.array_equal(e1, e2)                      # embedding 确定性
    X = np.random.default_rng(0).normal(size=(300, 256)).astype(np.float32)
    head = fit_head_fixed(X, y[:300], 1, seed=2, device="cuda")
    _ = predict_head(head, X[:10], "cuda")
    after = model.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)


# 6. checkpoint 往返
def test_checkpoint_roundtrip(tmp_path):
    m = build_model("tcn", EXP["models"]["tcn"])
    p = tmp_path / "c.pt"
    torch.save({"state_dict": m.state_dict()}, p)
    m2 = build_model("tcn", EXP["models"]["tcn"])
    m2.load_state_dict(torch.load(p, map_location="cpu", weights_only=False)["state_dict"])
    x = torch.randn(3, 12, 2500)
    with torch.no_grad():
        assert torch.equal(m.eval().embed(x), m2.eval().embed(x))


# 7. head 初始化可复现
def test_head_init_deterministic():
    set_determinism(False)
    torch.manual_seed(5)
    a = FusionHead(318)
    torch.manual_seed(5)
    b = FusionHead(318)
    assert torch.equal(a.net[0].weight, b.net[0].weight)


# 8. 内层划分患者隔离
@pytest.mark.parametrize("task,seed", [("MI", 20251019), ("CD", 20251021)])
def test_inner_split(task, seed):
    f = pd.read_csv(CFG.data_root / f"folds_{task}_seed{seed}.csv", index_col=0)
    y = f[task].to_numpy()
    g = f["patient_id"].to_numpy()
    k = 0
    tr = np.where(f["cv_fold"].to_numpy() != k)[0]
    va = np.where(f["cv_fold"].to_numpy() == k)[0]
    tri, vai = group_inner_split(g[tr], y[tr], 0.15, seed + 1000 + k)
    assert len(set(g[tr][tri]) & set(g[tr][vai])) == 0
    assert len(set(g[tr][vai]) & set(g[va])) == 0


# 9. fold 9 / fold 10 不在 D′ 训练集
def test_fold9_10_excluded():
    pool = set(LAB.index[(LAB["has_diagnostic"] == 1) & (LAB["strat_fold"].isin(EXP["data"]["folds_train"]))])
    for t in ("MI", "CD"):
        for s in EXP["seeds"]:
            f = pd.read_csv(CFG.data_root / f"folds_{t}_seed{s}.csv", index_col=0)
            assert set(f.index) == pool
    assert len(pool & set(LAB.index[LAB["is_test10"] == 1])) == 0


# 10. p 值格式
def test_format_p():
    assert format_p(0.0, 1000) == "p < 0.002"
    assert format_p(0.004, 1000) == "p = 0.004"
    assert format_p(float("nan"), 1000) == "NA"
