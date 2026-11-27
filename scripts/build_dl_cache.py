# -*- coding: utf-8 -*-
"""构建路线 C 的深度学习输入缓存。

形状 (N, 12, 2500) float32，单位 mV；预处理：
  records500 -> 250 Hz 抗混叠降采样 -> 0.5–40 Hz 零相位带通（与 Phase 1 A 组一致）
只包含 fold 1–8 + fold 9；fold 10 严禁进入。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.ecgbase.config import load_project_config  # noqa: E402
from src.ecgbase.io import read_ptbxl_record  # noqa: E402
from src.ecgbase.preprocess import bandpass, resample_to_target  # noqa: E402

cfg = load_project_config()
FS = float(cfg.sampling_rate)
N_SAMPLES = 2500
OUT_DIR = cfg.data_root
CACHE = OUT_DIR / "dl_signals.npy"
INDEX = OUT_DIR / "dl_index.parquet"

labels = pd.read_parquet(OUT_DIR / "labels.parquet")
meta = pd.read_csv(cfg.ptbxl_root / "ptbxl_database.csv", index_col="ecg_id")

allowed = labels["in_cv_pool"].eq(1) | labels["is_val9"].eq(1)
ids = labels.index[allowed].tolist()
assert not labels.loc[ids, "is_test10"].any(), "fold 10 不得进入缓存"

arr = np.lib.format.open_memmap(CACHE, mode="w+", dtype=np.float32,
                                shape=(len(ids), 12, N_SAMPLES))
t0 = time.time()
bad = []
for k, eid in enumerate(ids):
    try:
        rec = read_ptbxl_record(cfg.ptbxl_root / (meta.loc[eid, "filename_hr"] + ".hea"),
                                record_id=str(eid))
        sig = resample_to_target(rec.signal, rec.fs, FS)      # (2500,12)
        sig = bandpass(sig, FS, 0.5, 40.0, order=3)
        arr[k] = np.ascontiguousarray(sig.T)                  # (12,2500)
    except Exception as exc:
        bad.append((int(eid), f"{type(exc).__name__}:{exc}"))
        arr[k] = 0.0
    if (k + 1) % 2000 == 0:
        print(f"  {k+1}/{len(ids)} elapsed {(time.time()-t0)/60:.1f} min", flush=True)
arr.flush()
del arr

pd.DataFrame({"ecg_id": [int(i) for i in ids]}).to_parquet(INDEX)
print(f"cache {CACHE} shape=({len(ids)},12,{N_SAMPLES}) "
      f"size={CACHE.stat().st_size/1024**3:.2f} GB bad={len(bad)} elapsed={(time.time()-t0)/60:.1f} min")
if bad:
    print("bad records:", bad[:10])
