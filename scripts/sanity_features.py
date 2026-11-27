# -*- coding: utf-8 -*-
"""特征分布 sanity check：对前 N 条记录提取并输出关键特征的描述统计。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.features.extract import extract_one  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 100
labels = pd.read_parquet(ROOT / "data/phase1/labels.parquet")
meta = pd.read_csv("data/raw/ptb-xl/ptbxl_database.csv", index_col="ecg_id")
ids = labels.index[:N]
rows = [extract_one(i, meta.loc[i, "filename_hr"], int(labels.loc[i, "patient_id"])) for i in ids]
df = pd.DataFrame(rows)
print("ok_A", df.ok_A.mean(), "ok_B", df.ok_B.mean(), "n_beats", df.n_beats.describe().to_dict())
cols = ["hr_bpm", "qrs_dur_ms", "qt_ms", "qtc_bazett_ms", "pr_ms", "qrs_axis_deg",
        "sokolow_lyon_mv", "cornell_mv", "st_max_abs_mv", "t_amp_max_abs_mv",
        "bp_8_15_rel", "dominant_freq_hz"]
print(df[cols].describe().T[["mean", "std", "min", "25%", "50%", "75%", "max"]].round(2).to_string())
print("fail:", df.loc[df.ok_A == 0, "fail_reason"].value_counts().to_dict())
print("PR missing %:", round(df.pr_ms.isna().mean() * 100, 1))
