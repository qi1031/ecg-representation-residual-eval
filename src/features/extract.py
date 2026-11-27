# -*- coding: utf-8 -*-
"""单条记录的 A/B 特征提取（确定性）。

管线：records500 -> mV -> 250 Hz 抗混叠降采样
  A：0.5–40 Hz 零相位带通后做波形定位与形态测量（保留 mV）
  B：在 250 Hz 原始重采样信号上做 Welch / db4（保留全频带，含 D1/D2）
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.ecgbase.config import load_project_config
from src.ecgbase.io import read_ptbxl_record
from src.ecgbase.preprocess import bandpass, resample_to_target
from src.features.delineate import delineate_record
from src.features.morphology import extract_morphology
from src.features.spectral import extract_spectral

cfg = load_project_config()
FS = float(cfg.sampling_rate)


def record_path(filename_hr: str) -> Path:
    return cfg.ptbxl_root / (str(filename_hr) + ".hea")


def extract_one(ecg_id: int, filename_hr: str, patient_id: int | None = None) -> dict:
    out = {"ecg_id": int(ecg_id), "patient_id": patient_id,
           "ok_A": 0, "ok_B": 0, "fail_reason": "", "n_beats": 0}
    try:
        rec = read_ptbxl_record(record_path(filename_hr), record_id=str(ecg_id),
                                patient_id=patient_id)
        sig = resample_to_target(rec.signal, rec.fs, FS)          # (2500, 12) mV
    except Exception as exc:
        out["fail_reason"] = f"read:{type(exc).__name__}"
        return out

    # ---- B（原始 250 Hz）
    try:
        out.update(extract_spectral(sig, FS))
        out["ok_B"] = 1
    except Exception as exc:
        out["fail_reason"] += f"|B:{type(exc).__name__}"

    # ---- A（0.5–40 Hz 带通）
    try:
        filt = bandpass(sig, FS, 0.5, 40.0, order=3)
        delin = delineate_record(filt, FS)
        out["n_beats"] = len(delin["beats"])
        if delin["ok"]:
            out.update(extract_morphology(filt, FS, delin))
            out["ok_A"] = 1
        else:
            out["fail_reason"] += f"|A:{delin['reason']}"
    except Exception as exc:
        out["fail_reason"] += f"|A:{type(exc).__name__}"
    return out
