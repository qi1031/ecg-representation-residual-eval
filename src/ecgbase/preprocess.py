# -*- coding: utf-8 -*-
"""预处理：抗混叠重采样、可选带通、训练折内标准化。

来源：复制并改编自原项目 ``datasets/preprocessing.py``（2026-11-03，116 行）。
改动：增加带通滤波辅助函数；其余逻辑保持（resample_poly up=1 down=2 kaiser5）。
"""
from __future__ import annotations

from dataclasses import dataclass
from math import gcd

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt


def resample_to_target(signal: np.ndarray, fs_in: float, fs_out: float,
                       axis: int = 0) -> np.ndarray:
    """多相抗混叠重采样，返回 float32 (n_samples, n_leads)。"""
    if signal.ndim != 2:
        raise ValueError("signal 必须是 (n_samples, n_leads)")
    if abs(fs_in - fs_out) < 1e-9:
        return np.ascontiguousarray(signal, dtype=np.float32)
    fi, fo = int(round(fs_in)), int(round(fs_out))
    g = gcd(fi, fo)
    up, down = fo // g, fi // g
    out = resample_poly(signal, up, down, axis=axis,
                        window=("kaiser", 5.0), padtype="constant")
    return np.ascontiguousarray(out, dtype=np.float32)


def bandpass(signal: np.ndarray, fs: float, low: float, high: float,
             order: int = 3) -> np.ndarray:
    """零相位 Butterworth 带通（仅用于特征计算的辅助信号，不改变主信号）。"""
    nyq = fs / 2.0
    sos = butter(order, [low / nyq, high / nyq], btype="bandpass", output="sos")
    return sosfiltfilt(sos, signal, axis=0).astype(np.float32)


@dataclass
class LeadStandardizer:
    mean: np.ndarray
    std: np.ndarray

    def __post_init__(self) -> None:
        self.mean = np.asarray(self.mean, dtype=np.float64)
        self.std = np.asarray(self.std, dtype=np.float64)
        if self.mean.shape != self.std.shape:
            raise ValueError("mean/std 形状不一致")

    @classmethod
    def fit(cls, signal: np.ndarray, eps: float = 1e-6) -> "LeadStandardizer":
        return cls(mean=signal.astype(np.float64).mean(axis=0),
                   std=np.maximum(signal.astype(np.float64).std(axis=0), eps))

    def transform(self, signal: np.ndarray) -> np.ndarray:
        return ((signal - self.mean) / self.std).astype(np.float32)
