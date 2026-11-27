# -*- coding: utf-8 -*-
"""D′ 核心：双 backbone、embedding、融合 head。"""
from __future__ import annotations

import copy
import hashlib
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

# 必须在 CUDA 初始化前设置，否则 cuBLAS 无法进入确定性模式
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from src.dl.models import build_model
from src.dl.train import ECGDataset, NormStats, lead_stats, set_seed
from src.experiments.pipeline import Preprocessor

RAW_MV = ["sokolow_lyon_mv", "cornell_mv", "st_max_abs_mv", "t_amp_max_abs_mv"]
RAW_SCALE_MV = 5.0


def set_determinism(enabled: bool) -> None:
    """按架构固定 cuDNN 行为；enabled=True 时要求逐位确定。"""
    torch.backends.cudnn.benchmark = not enabled
    torch.backends.cudnn.deterministic = enabled
    torch.use_deterministic_algorithms(enabled, warn_only=False)


def _loop(model, dl, opt, crit, scaler, device, amp=True):
    model.train()
    tot, nb = 0.0, 0
    for xb, yb in dl:
        xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=amp):
            loss = crit(model(xb), yb)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        tot += float(loss.detach())
        nb += 1
    return tot / max(nb, 1)


def train_backbone(cache, tr_idx, y_tr, va_idx, y_va, arch: str, model_cfg: dict,
                   train_cfg: dict, seed: int, device: str = "cuda",
                   deterministic: bool = True):
    """backbone-a：内层训练/验证，早停后返回最优模型与元信息。"""
    set_determinism(deterministic)
    set_seed(seed)
    stats = lead_stats(cache, tr_idx)
    dl_tr = DataLoader(ECGDataset(cache, tr_idx, y_tr, stats),
                       batch_size=train_cfg["batch_size"], shuffle=True,
                       num_workers=train_cfg.get("num_workers", 0))
    dl_va = DataLoader(ECGDataset(cache, va_idx, y_va, stats), batch_size=256, shuffle=False)
    model = build_model(arch, model_cfg).to(device)
    n_pos = float(y_tr.sum())
    pos_weight = torch.tensor([(len(y_tr) - n_pos) / max(n_pos, 1.0)], device=device)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=train_cfg["lr"],
                            weight_decay=train_cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=train_cfg["max_epochs"])
    scaler = torch.amp.GradScaler("cuda", enabled=train_cfg.get("amp", True))
    best = {"auroc": -np.inf, "epoch": -1, "state": None}
    for ep in range(train_cfg["max_epochs"]):
        loss = _loop(model, dl_tr, opt, crit, scaler, device)
        sched.step()
        p = predict_backbone(model, cache, va_idx, stats, device)
        auc = roc_auc_score(y_va, p) if len(np.unique(y_va)) > 1 else float("nan")
        if np.isfinite(auc) and auc > best["auroc"]:
            best = {"auroc": float(auc), "epoch": ep, "state": copy.deepcopy(model.state_dict())}
        elif ep - best["epoch"] >= train_cfg["patience"]:
            break
    if best["state"] is not None:
        model.load_state_dict(best["state"])
    return model, {"best_epoch": best["epoch"], "best_inner_auroc": best["auroc"],
                   "stats": stats, "final_train_loss": loss}


def train_backbone_fixed(cache, tr_idx, y_tr, epochs: int, arch: str, model_cfg: dict,
                         train_cfg: dict, seed: int, device: str = "cuda",
                         deterministic: bool = True):
    """backbone-b：完整外层训练集，固定轮数（= backbone-a 的 best epoch），无早停。"""
    set_determinism(deterministic)
    set_seed(seed)
    stats = lead_stats(cache, tr_idx)
    dl_tr = DataLoader(ECGDataset(cache, tr_idx, y_tr, stats),
                       batch_size=train_cfg["batch_size"], shuffle=True,
                       num_workers=train_cfg.get("num_workers", 0))
    model = build_model(arch, model_cfg).to(device)
    n_pos = float(y_tr.sum())
    pos_weight = torch.tensor([(len(y_tr) - n_pos) / max(n_pos, 1.0)], device=device)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=train_cfg["lr"],
                            weight_decay=train_cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    scaler = torch.amp.GradScaler("cuda", enabled=train_cfg.get("amp", True))
    for _ in range(max(1, epochs + 1)):
        loss = _loop(model, dl_tr, opt, crit, scaler, device)
        sched.step()
    return model, {"epochs": max(1, epochs + 1), "stats": stats, "final_train_loss": loss}


@torch.no_grad()
def predict_backbone(model, cache, idx, stats: NormStats, device: str = "cuda",
                     batch: int = 256) -> np.ndarray:
    model.eval()
    dl = DataLoader(ECGDataset(cache, idx, np.zeros(len(idx), dtype=np.float32), stats),
                    batch_size=batch, shuffle=False)
    out = []
    for xb, _ in dl:
        xb = xb.to(device)
        with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
            out.append(torch.sigmoid(model(xb).float()).cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def embed_records(model, cache, idx, stats: NormStats, device: str = "cuda",
                  batch: int = 256) -> np.ndarray:
    model.eval()
    dl = DataLoader(ECGDataset(cache, idx, np.zeros(len(idx), dtype=np.float32), stats),
                    batch_size=batch, shuffle=False)
    out = []
    for xb, _ in dl:
        out.append(model.embed(xb.to(device)).float().cpu().numpy())
    return np.concatenate(out)


class FusionHead(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 128, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def build_matrix(emb: np.ndarray, ids: np.ndarray, A: pd.DataFrame, B: pd.DataFrame,
                 group: str, pre: Optional[dict] = None) -> Tuple[np.ndarray, dict]:
    """按组别拼接 [emb | A_std | B_std | A_raw]。pre 为 None 时在该 ids 上拟合。"""
    ids = np.asarray(ids)
    parts = [emb]
    state = dict(pre or {})
    raw_block = None
    if "A" in group:
        a = A.loc[ids].to_numpy(dtype=np.float64)
        if pre is None:
            pa = Preprocessor().fit(a)
            state["A"] = pa
        else:
            pa = state["A"]
        parts.append(pa.transform(a))
        raw = A.loc[ids, RAW_MV].to_numpy(dtype=np.float64)
        if pre is None:
            med = np.nanmedian(raw, axis=0)
            med = np.where(np.isfinite(med), med, 0.0)
            state["raw_median"] = med
        else:
            med = state["raw_median"]
        raw_block = np.where(np.isnan(raw), med, raw) / RAW_SCALE_MV
    if "B" in group:
        b = B.loc[ids].to_numpy(dtype=np.float64)
        if pre is None:
            pb = Preprocessor().fit(b)
            state["B"] = pb
        else:
            pb = state["B"]
        parts.append(pb.transform(b))
    if raw_block is not None:
        parts.append(raw_block)
    return np.concatenate(parts, axis=1).astype(np.float32), state


def train_head(Xtr, ytr, Xva, yva, seed: int, max_epochs: int = 200,
               patience: int = 20, lr: float = 1e-3, wd: float = 1e-4,
               batch: int = 256, device: str = "cuda"):
    set_seed(seed)
    model = FusionHead(Xtr.shape[1]).to(device)
    n_pos = float(ytr.sum())
    pos_weight = torch.tensor([(len(ytr) - n_pos) / max(n_pos, 1.0)], device=device)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
    xb_all = torch.from_numpy(Xtr).to(device)
    yb_all = torch.from_numpy(ytr.astype(np.float32)).to(device)
    xv = torch.from_numpy(Xva).to(device)
    best = {"auroc": -np.inf, "epoch": -1, "state": None}
    for ep in range(max_epochs):
        model.train()
        perm = torch.randperm(len(xb_all), device=device)
        for i in range(0, len(perm), batch):
            idx = perm[i:i + batch]
            opt.zero_grad(set_to_none=True)
            loss = crit(model(xb_all[idx]), yb_all[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            p = torch.sigmoid(model(xv)).cpu().numpy()
        auc = roc_auc_score(yva, p) if len(np.unique(yva)) > 1 else float("nan")
        if np.isfinite(auc) and auc > best["auroc"]:
            best = {"auroc": float(auc), "epoch": ep, "state": copy.deepcopy(model.state_dict())}
        elif ep - best["epoch"] >= patience:
            break
    model.load_state_dict(best["state"])
    return model, {"best_epoch": best["epoch"], "best_auroc": best["auroc"]}


def fit_head_fixed(X, y, epochs: int, seed: int, lr: float = 1e-3, wd: float = 1e-4,
                   batch: int = 256, device: str = "cuda"):
    set_seed(seed)
    model = FusionHead(X.shape[1]).to(device)
    n_pos = float(y.sum())
    pos_weight = torch.tensor([(len(y) - n_pos) / max(n_pos, 1.0)], device=device)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    xb_all = torch.from_numpy(X).to(device)
    yb_all = torch.from_numpy(y.astype(np.float32)).to(device)
    for _ in range(max(1, epochs + 1)):
        model.train()
        perm = torch.randperm(len(xb_all), device=device)
        for i in range(0, len(perm), batch):
            idx = perm[i:i + batch]
            opt.zero_grad(set_to_none=True)
            loss = crit(model(xb_all[idx]), yb_all[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
    return model


@torch.no_grad()
def predict_head(model, X, device: str = "cuda") -> np.ndarray:
    model.eval()
    x = torch.from_numpy(X).to(device)
    return torch.sigmoid(model(x)).cpu().numpy()


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()
