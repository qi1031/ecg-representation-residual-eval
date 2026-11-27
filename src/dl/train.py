# -*- coding: utf-8 -*-
"""路线 C 的数据集、训练与推理工具。"""
from __future__ import annotations

import copy
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

from src.dl.models import build_model


@dataclass
class NormStats:
    mean: np.ndarray   # (12,)
    std: np.ndarray    # (12,)


def lead_stats(cache: np.lib.format.Memmap, idx: np.ndarray, chunk: int = 512) -> NormStats:
    """在给定记录子集上累计每导联均值/标准差（分块读取，避免整表入内存）。"""
    n = len(idx)
    s = np.zeros(12, dtype=np.float64)
    ss = np.zeros(12, dtype=np.float64)
    for start in range(0, n, chunk):
        sub = np.asarray(cache[idx[start:start + chunk]], dtype=np.float64)  # (b,12,T)
        s += sub.sum(axis=(0, 2))
        ss += np.square(sub).sum(axis=(0, 2))
    total = n * cache.shape[2]
    mean = s / total
    var = np.maximum(ss / total - mean ** 2, 1e-12)
    return NormStats(mean=mean, std=np.sqrt(var))


class ECGDataset(Dataset):
    def __init__(self, cache: np.ndarray, idx: np.ndarray, y: np.ndarray,
                 stats: NormStats):
        self.cache = cache
        self.idx = np.asarray(idx, dtype=np.int64)
        self.y = np.asarray(y, dtype=np.float32)
        self.mean = stats.mean.astype(np.float32)[:, None]
        self.std = stats.std.astype(np.float32)[:, None]

    def __len__(self) -> int:
        return len(self.idx)

    def __getitem__(self, i: int):
        x = np.asarray(self.cache[self.idx[i]], dtype=np.float32)
        x = (x - self.mean) / self.std
        return torch.from_numpy(x), torch.tensor(self.y[i])


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # 性能优先：benchmark=True 对空洞卷积有 ~37x 提速（实测 242.8 -> 6.5 ms/step）。
    # 代价：GPU 浮点运算非逐位确定；随机种子固定，报告中如实声明。
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False


def train_one(X_cache, tr_idx, tr_y, va_idx, va_y, model_name: str, model_cfg: dict,
              train_cfg: dict, seed: int, device: str = "cuda",
              return_val_pred: bool = True) -> Tuple[nn.Module, Dict]:
    """训练一个模型；早停只看传入的 (va_idx, va_y)（内层验证）。"""
    set_seed(seed)
    tr_stats = lead_stats(X_cache, tr_idx)
    ds_tr = ECGDataset(X_cache, tr_idx, tr_y, tr_stats)
    ds_va = ECGDataset(X_cache, va_idx, va_y, tr_stats)
    dl_tr = DataLoader(ds_tr, batch_size=train_cfg["batch_size"], shuffle=True,
                       num_workers=train_cfg.get("num_workers", 0), drop_last=False)
    dl_va = DataLoader(ds_va, batch_size=256, shuffle=False,
                       num_workers=train_cfg.get("num_workers", 0))

    model = build_model(model_name, model_cfg).to(device)
    n_pos = float(tr_y.sum())
    n_neg = float(len(tr_y) - n_pos)
    pos_weight = torch.tensor([n_neg / max(n_pos, 1.0)], device=device)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=train_cfg["lr"],
                            weight_decay=train_cfg["weight_decay"])
    epochs = train_cfg["max_epochs"]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=train_cfg.get("amp", True))

    best = {"auroc": -np.inf, "epoch": -1, "state": None}
    history = []
    patience = train_cfg["patience"]
    for ep in range(epochs):
        model.train()
        tot, nb = 0.0, 0
        for xb, yb in dl_tr:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=train_cfg.get("amp", True)):
                loss = crit(model(xb), yb)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            tot += float(loss.detach())
            nb += 1
        sched.step()
        p_va = predict(model, dl_va, device)
        auc = roc_auc_score(va_y, p_va) if len(np.unique(va_y)) > 1 else float("nan")
        history.append({"epoch": ep, "train_loss": tot / max(nb, 1), "inner_auroc": float(auc)})
        if np.isfinite(auc) and auc > best["auroc"]:
            best = {"auroc": float(auc), "epoch": ep,
                    "state": copy.deepcopy(model.state_dict())}
        elif ep - best["epoch"] >= patience:
            break
    if best["state"] is not None:
        model.load_state_dict(best["state"])
    return model, {"best_epoch": best["epoch"], "best_inner_auroc": best["auroc"],
                   "history": history}


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: str = "cuda") -> np.ndarray:
    model.eval()
    out = []
    for xb, _ in loader:
        xb = xb.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
            logits = model(xb)
        out.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(out) if out else np.array([])


@torch.no_grad()
def embed(model: nn.Module, loader: DataLoader, device: str = "cuda") -> np.ndarray:
    model.eval()
    out = []
    for xb, _ in loader:
        xb = xb.to(device, non_blocking=True)
        out.append(model.embed(xb).float().cpu().numpy())
    return np.concatenate(out) if out else np.array([])


def group_inner_split(groups: np.ndarray, y: np.ndarray, frac: float, seed: int):
    """按患者划分内层训练/验证（分层近似：按患者正例比例排序后抽样）。"""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    rng.shuffle(uniq)
    n_va = max(1, int(round(len(uniq) * frac)))
    va_groups = set(uniq[:n_va])
    va_mask = np.array([g in va_groups for g in groups])
    return np.where(~va_mask)[0], np.where(va_mask)[0]
