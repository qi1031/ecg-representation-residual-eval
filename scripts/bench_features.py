# -*- coding: utf-8 -*-
"""快速基准：对 30 条记录计时并检查特征非有限值比例。"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.features.extract import extract_one  # noqa: E402

cfg = pd.read_parquet(ROOT / "data/phase1/labels.parquet")
meta = pd.read_csv(Path(sys.argv[1] if len(sys.argv) > 1 else
                        "data/raw/ptb-xl/ptbxl_database.csv"),
                   index_col="ecg_id")
ids = cfg.index[:30]
t0 = time.time()
rows = []
for i in ids:
    rows.append(extract_one(i, meta.loc[i, "filename_hr"], int(cfg.loc[i, "patient_id"])))
dt = time.time() - t0
df = pd.DataFrame(rows)
print(f"30 records in {dt:.1f}s -> {dt/30*1000:.0f} ms/record; "
      f"项目全量 19,267 条预计 {dt/30*19267/60:.1f} min")
print("ok_A", df.ok_A.mean(), "ok_B", df.ok_B.mean(), "beats med", df.n_beats.median())
num = df.select_dtypes("number").drop(columns=["ecg_id", "patient_id", "ok_A", "ok_B", "n_beats"])
print("nan ratio per feature (top 10):")
print((num.isna().mean().sort_values(ascending=False).head(10) * 100).round(1).to_string())
print(df.fail_reason.value_counts().head())
