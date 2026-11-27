# -*- coding: utf-8 -*-
"""Phase 4.5A：信号兼容性统计与重复组标签一致性（只读）。"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ecgbase.config import load_project_config
from src.ecgbase.io import read_georgia_record
from src.ecgbase.preprocess import bandpass, resample_to_target

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "reports"
G = Path(__file__).resolve().parents[1] / "data" / "raw" / "georgia"
cfg = load_project_config()

sig = pd.read_csv(R / "phase4_5A_georgia_signal_records.csv", encoding="utf-8-sig")
rec = pd.read_csv(R / "phase4_5A_georgia_record_codes.csv", encoding="utf-8-sig")

# 重复组标签一致性
dup = sig.dropna(subset=["signal_sha1"]).groupby("signal_sha1")["record_id"].apply(list)
dup = {k: v for k, v in dup.items() if len(v) > 1}
code_map = dict(zip(rec.record_id, rec.codes.fillna("")))
same, diff = 0, []
for ids in dup.values():
    cs = {code_map.get(i, "") for i in ids}
    if len(cs) == 1:
        same += 1
    else:
        diff.append({i: code_map.get(i, "") for i in ids})

# Georgia 处理后的训练分布（抽样 400 + 所有短记录）
random.seed(20251019)
short = sig[sig.duration_sec < 10].record_id.tolist()
badlead = sig[(sig.zero_leads > 0) | (sig.saturated_samples > 0)].record_id.tolist()
pool = sorted(set(short) | set(badlead))
rest = [r for r in sig.record_id.tolist() if r not in set(pool)]
pool += random.sample(rest, min(400, len(rest)))

sums = np.zeros(12, dtype=np.float64)
sq = np.zeros(12, dtype=np.float64)
n = 0
failed = []
for rid in pool:
    try:
        r = read_georgia_record(G / f"{rid}.hea")
        x = resample_to_target(r.signal, r.fs, 250.0)
        x = bandpass(x, 250.0, 0.5, 40.0, order=3)
        sums += x.sum(axis=0)
        sq += np.square(x, dtype=np.float64).sum(axis=0)
        n += x.shape[0]
    except Exception as exc:  # noqa: BLE001
        failed.append((rid, f"{type(exc).__name__}: {exc}"))
mean_g = sums / n
std_g = np.sqrt(np.maximum(sq / n - mean_g ** 2, 1e-12))

# PTB-XL 训练缓存分布（前 5000 条）
cache = np.load(cfg.data_root / "dl_signals.npy", mmap_mode="r")
k = min(5000, cache.shape[0])
sub = np.asarray(cache[:k], dtype=np.float64)  # (N,12,T)
mean_p = sub.mean(axis=(0, 2))
std_p = sub.std(axis=(0, 2))

out = {
    "n_sampled_georgia": len(pool),
    "n_failed_processing": len(failed),
    "failed": failed,
    "n_short_records": len(short),
    "n_badlead_or_saturation_records": len(badlead),
    "georgia_processed_mean_mV": dict(zip(cfg.leads, np.round(mean_g, 5).tolist())),
    "georgia_processed_std_mV": dict(zip(cfg.leads, np.round(std_g, 5).tolist())),
    "ptbxl_train_mean_mV": dict(zip(cfg.leads, np.round(mean_p, 5).tolist())),
    "ptbxl_train_std_mV": dict(zip(cfg.leads, np.round(std_p, 5).tolist())),
    "std_ratio_georgia_over_ptbxl": dict(zip(cfg.leads, np.round(std_g / std_p, 4).tolist())),
    "duplicate_groups": len(dup),
    "duplicate_groups_same_codes": same,
    "duplicate_groups_different_codes": len(diff),
    "duplicate_label_conflicts": diff[:20],
    "ptbxl_cache_shape": list(cache.shape),
    "ptbxl_stats_n": k,
}
(R / "phase4_5A_georgia_signal_compat.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print("compat written")
