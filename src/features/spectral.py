# -*- coding: utf-8 -*-
"""B 组：频域（Welch）与小波（db4）特征，共 24 个。

不使用任何形态学测量；参数固定于 spec.FEATURE_PARAMS。
"""
from __future__ import annotations

import numpy as np
import pywt
from scipy.signal import welch

from src.features.spec import B_SPEC, FEATURE_PARAMS

LI = {name: i for i, name in enumerate(
    ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"])}


def _psd(x: np.ndarray, fs: float):
    p = FEATURE_PARAMS["welch"]
    return welch(x, fs=fs, nperseg=min(p["nperseg"], len(x)), noverlap=p["noverlap"],
                 window=p["window"], detrend=p["detrend"], scaling="density")


def _band(f, psd, lo, hi):
    m = (f >= lo) & (f < hi)
    return float(psd[m].sum()) if m.any() else 0.0


def _wavelet_rel(x: np.ndarray):
    p = FEATURE_PARAMS["wavelet"]
    coeffs = pywt.wavedec(x, p["name"], level=p["level"], mode=p["mode"])
    energy = np.array([float(np.sum(c ** 2)) for c in coeffs])
    total = energy.sum()
    return energy / total if total > 0 else np.full(len(energy), np.nan)


def extract_spectral(sig: np.ndarray, fs: float) -> dict:
    n_leads = sig.shape[1]
    bands = FEATURE_PARAMS["welch_bands"]
    rel = np.zeros((n_leads, len(bands)))
    ent = np.zeros(n_leads)
    dom = np.zeros(n_leads)
    ratio = np.zeros(n_leads)
    rel_8_15 = np.zeros(n_leads)
    wav = np.zeros((n_leads, 6))

    for l in range(n_leads):
        f, psd = _psd(sig[:, l], fs)
        total = _band(f, psd, 0.5, 45.0)
        if total <= 0:
            rel[l] = np.nan
            ent[l] = dom[l] = ratio[l] = np.nan
            rel_8_15[l] = np.nan
            wav[l] = np.nan
            continue
        for k, (lo, hi) in enumerate(bands):
            rel[l, k] = _band(f, psd, lo, hi) / total
        m = (f >= 0.5) & (f < 45.0)
        p = psd[m] / total
        p = p[p > 0]
        ent[l] = float(-np.sum(p * np.log(p)) / np.log(len(p))) if len(p) > 1 else np.nan
        dom[l] = float(f[m][int(np.argmax(psd[m]))])
        ratio[l] = rel[l, 0] / rel[l, 4] if rel[l, 4] > 0 else np.nan
        rel_8_15[l] = rel[l, 2]
        wav[l] = _wavelet_rel(sig[:, l])

    wav_mean = np.nanmean(wav, axis=0)
    wav_mean = wav_mean / wav_mean.sum() if np.isfinite(wav_mean).all() and wav_mean.sum() > 0 else wav_mean
    p = wav_mean[wav_mean > 0]
    wav_ent = float(-np.sum(p * np.log(p)) / np.log(len(p))) if len(p) > 1 else np.nan

    v1v3 = [LI["V1"], LI["V2"], LI["V3"]]
    v5v6 = [LI["V5"], LI["V6"]]
    a = float(np.nanmean(rel_8_15[v1v3]))
    b = float(np.nanmean(rel_8_15[v5v6]))

    feats = {
        "bp_0p5_4_rel": float(np.nanmean(rel[:, 0])),
        "bp_4_8_rel": float(np.nanmean(rel[:, 1])),
        "bp_8_15_rel": float(np.nanmean(rel[:, 2])),
        "bp_15_30_rel": float(np.nanmean(rel[:, 3])),
        "bp_30_45_rel": float(np.nanmean(rel[:, 4])),
        "spectral_entropy": float(np.nanmean(ent)),
        "dominant_freq_hz": float(np.nanmean(dom)),
        "band_ratio_low_high": float(np.nanmean(ratio)),
        "wav_rel_A5": float(wav_mean[0]),
        "wav_rel_D5": float(wav_mean[1]),
        "wav_rel_D4": float(wav_mean[2]),
        "wav_rel_D3": float(wav_mean[3]),
        "wav_rel_D2": float(wav_mean[4]),
        "wav_rel_D1": float(wav_mean[5]),
        "wav_v5_rel_A5": float(wav[LI["V5"], 0]),
        "wav_v5_rel_D5": float(wav[LI["V5"], 1]),
        "wav_v5_rel_D4": float(wav[LI["V5"], 2]),
        "wav_v5_rel_D3": float(wav[LI["V5"], 3]),
        "wav_v5_rel_D2": float(wav[LI["V5"], 4]),
        "wav_v5_rel_D1": float(wav[LI["V5"], 5]),
        "wav_entropy": wav_ent,
        "bp_8_15_v1v3_rel": a,
        "bp_8_15_v5v6_rel": b,
        "bp_8_15_ratio_v5v6_v1v3": (b / a) if (np.isfinite(a) and a > 0) else float("nan"),
    }
    expected = [n for n, *_ in B_SPEC]
    if list(feats.keys()) != expected:
        raise AssertionError(f"B 特征与 spec 不一致: {set(feats) ^ set(expected)}")
    return feats
