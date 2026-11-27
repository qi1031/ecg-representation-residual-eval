# -*- coding: utf-8 -*-
"""路线 C 快速基准：单折 3 epoch，测时间并确认能学习。"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from src.dl.train import (ECGDataset, group_inner_split, lead_stats,  # noqa: E402
                          predict, train_one)
from src.ecgbase.config import load_project_config  # noqa: E402

cfg = load_project_config()
cache = np.load(cfg.data_root / "dl_signals.npy", mmap_mode="r")
idx_df = pd.read_parquet(cfg.data_root / "dl_index.parquet")
pos = {int(e): i for i, e in enumerate(idx_df.ecg_id)}

folds = pd.read_csv(cfg.data_root / "folds_MI_seed20251019.csv", index_col=0)
y = folds["MI"].to_numpy().astype(int)
rows = np.array([pos[int(e)] for e in folds.index])
tr_o = np.where(folds["cv_fold"].to_numpy() != 0)[0]
va_o = np.where(folds["cv_fold"].to_numpy() == 0)[0]
tr_i, va_i = group_inner_split(folds["patient_id"].to_numpy()[tr_o], y[tr_o], 0.15, 42)

for mname, mcfg in [("resnet", {"width": 64, "blocks": [2, 2, 2, 2], "kernel": 7, "dropout": 0.1}),
                    ("tcn", {"channels": 64, "dilations": [1, 2, 4, 8], "kernel": 3, "dropout": 0.1})]:
    t = time.time()
    model, info = train_one(cache, rows[tr_o][tr_i], y[tr_o][tr_i],
                            rows[tr_o][va_i], y[tr_o][va_i], mname, mcfg,
                            {"batch_size": 64, "max_epochs": 3, "patience": 5, "lr": 1e-3,
                             "weight_decay": 1e-4, "amp": True, "num_workers": 0}, seed=42)
    stats = lead_stats(cache, rows[tr_o][tr_i])
    from torch.utils.data import DataLoader
    ds = ECGDataset(cache, rows[va_o], y[va_o], stats)
    p = predict(model, DataLoader(ds, batch_size=256))
    print(f"{mname}: 3 epochs {time.time()-t:.1f}s | inner_auroc {info['best_inner_auroc']:.3f} | "
          f"outer_auroc {roc_auc_score(y[va_o], p):.3f}")
