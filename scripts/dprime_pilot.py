# -*- coding: utf-8 -*-
"""D′ pilot：维度、隔离、冻结、checkpoint、确定性、显存与耗时。"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from src.dl.models import build_model  # noqa: E402
from src.dl.train import ECGDataset, group_inner_split, lead_stats, set_seed  # noqa: E402
from src.dprime.core import (FusionHead, build_matrix, embed_records,  # noqa: E402
                             fit_head_fixed, predict_backbone, predict_head,
                             set_determinism, train_backbone, train_head)
from src.ecgbase.config import dump_json, load_project_config  # noqa: E402

cfg = load_project_config()
exp = yaml.safe_load((ROOT / "configs" / "phase2.yaml").read_text(encoding="utf-8"))
OUT = ROOT / "data" / "phase2_1"
OUT.mkdir(parents=True, exist_ok=True)
device = "cuda"

res = {}
# 1) 维度
dims = {}
x = torch.randn(2, 12, 2500)
for a in ("resnet", "tcn"):
    m = build_model(a, exp["models"][a]).eval()
    with torch.no_grad():
        dims[a] = int(m.embed(x).shape[1])
res["embed_dims"] = dims
res["fusion_dims"] = {a: {"C-only": dims[a], "C+A": dims[a] + 34 + 4,
                          "C+B": dims[a] + 24, "C+A+B": dims[a] + 34 + 4 + 24}
                      for a in dims}

# 2) 隔离
cache = np.load(cfg.data_root / "dl_signals.npy", mmap_mode="r")
idx_df = pd.read_parquet(cfg.data_root / "dl_index.parquet")
pos = {int(e): i for i, e in enumerate(idx_df.ecg_id)}
labels = pd.read_parquet(cfg.data_root / "labels.parquet")
folds = pd.read_csv(cfg.data_root / "folds_MI_seed20251019.csv", index_col=0)
y = folds["MI"].to_numpy().astype(int)
g = folds["patient_id"].to_numpy()
k = 0
tr = np.where(folds["cv_fold"].to_numpy() != k)[0]
va = np.where(folds["cv_fold"].to_numpy() == k)[0]
tr_i, va_i = group_inner_split(g[tr], y[tr], 0.15, 20251019 + 1000 + k)
res["isolation"] = {
    "outer_train_val_patient_overlap": len(set(g[tr]) & set(g[va])),
    "inner_train_val_patient_overlap": len(set(g[tr][tr_i]) & set(g[tr][va_i])),
    "inner_val_vs_outer_val": len(set(g[tr][va_i]) & set(g[va])),
    "n_outer_train": int(len(tr)), "n_outer_val": int(len(va)),
    "n_inner_train": int(len(tr_i)), "n_inner_val": int(len(va_i)),
}
rows = np.array([pos[int(e)] for e in folds.index])

# 3) 确定性：同一 seed 训练两次（小样本、少量 epoch），比较权重
sub = rows[tr_i][:600]
ysub = y[tr][tr_i][:600]
sub_va = rows[tr_i][600:800]
ysub_va = y[tr][tr_i][600:800]
hashes = []
t0 = time.time()
for _ in range(2):
    m, info = train_backbone(cache, sub, ysub, sub_va, ysub_va, "resnet", exp["models"]["resnet"],
                             {**exp["train"], "max_epochs": 3, "patience": 3}, seed=7,
                             device=device, deterministic=True)
    h = hashlib.sha256()
    for kk, v in sorted(m.state_dict().items()):
        h.update(kk.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    hashes.append(h.hexdigest())
res["deterministic_twice_identical"] = len(set(hashes)) == 1
res["deterministic_seconds_3ep"] = round(time.time() - t0, 1)

# 4) 冻结：backbone 参数在 head 训练前后不变
m, _ = train_backbone(cache, sub, ysub, sub_va, ysub_va, "resnet", exp["models"]["resnet"],
                      {**exp["train"], "max_epochs": 1, "patience": 2}, seed=7,
                      device=device, deterministic=True)
stats = lead_stats(cache, sub)
emb_tr = embed_records(m, cache, sub, stats, device)
emb_va = embed_records(m, cache, sub_va, stats, device)
A = pd.read_parquet(cfg.data_root / "features_A.parquet")
B = pd.read_parquet(cfg.data_root / "features_B.parquet")
ids_tr = folds.index[tr][tr_i][:600]
ids_va = folds.index[tr][tr_i][600:800]
Xtr, state = build_matrix(emb_tr, ids_tr, A, B, "A+B")
Xva, _ = build_matrix(emb_va, ids_va, A, B, "A+B", pre=state)
before = {kk: v.clone() for kk, v in m.state_dict().items()}
head, hinfo = train_head(Xtr, ysub, Xva, ysub_va, seed=11, max_epochs=3, patience=2)
after = m.state_dict()
res["frozen_backbone_unchanged"] = all(torch.equal(before[kk], after[kk]) for kk in before)
res["head_best_epoch"] = int(hinfo["best_epoch"])
res["head_inner_auroc"] = float(hinfo["best_auroc"])
res["fusion_input_dim"] = int(Xtr.shape[1])

# 5) checkpoint 往返
ckpt = OUT / "_pilot_ckpt.pt"
torch.save({"state_dict": m.state_dict(), "config": exp["models"]["resnet"]}, ckpt)
m2 = build_model("resnet", exp["models"]["resnet"]).to(device)
m2.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False)["state_dict"])
p1 = embed_records(m, cache, sub_va, stats, device)
p2 = embed_records(m2, cache, sub_va, stats, device)
res["checkpoint_roundtrip_identical"] = bool(np.array_equal(p1, p2))
ckpt.unlink()

# 6) embedding 重复提取一致
res["embedding_repeat_identical"] = bool(np.array_equal(
    embed_records(m, cache, sub_va, stats, device), p1))

# 7) TCN 确定性耗时
x = torch.randn(64, 12, 2500, device=device)
timing = {}
for det in (False, True):
    set_determinism(det)
    mm = build_model("tcn", exp["models"]["tcn"]).to(device)
    opt = torch.optim.AdamW(mm.parameters(), lr=1e-3)
    for _ in range(2):
        opt.zero_grad(); mm(x).sum().backward(); opt.step()
    torch.cuda.synchronize(); t = time.time()
    for _ in range(5):
        opt.zero_grad(); mm(x).sum().backward(); opt.step()
    torch.cuda.synchronize()
    timing["det" if det else "nondet"] = round((time.time() - t) / 5 * 1000, 1)
res["tcn_ms_per_step"] = timing
set_determinism(True)
res["gpu_max_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1024 ** 3, 2)

dump_json(res, OUT / "dprime_pilot.json")
print(json.dumps(res, ensure_ascii=False, indent=1))
