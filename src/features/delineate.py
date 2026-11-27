# -*- coding: utf-8 -*-
"""固定、可复现的 ECG 波形定位（R 峰、QRS 起止、ST、T、P）。

算法全部为确定性规则，无随机成分；参数固定在模块常量中。
失败不抛异常，返回 None，由上层统计失败率。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.signal import find_peaks

from src.ecgbase.preprocess import bandpass

FS = 250.0
LEAD_INDEX = {name: i for i, name in enumerate(
    ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"])}

# 固定参数
QRS_BAND = (5.0, 20.0)
ENV_WIN_S = 0.12
PEAK_MIN_DIST_S = 0.25
PEAK_HEIGHT_FRAC = 0.30
REFINE_S = 0.08
ONSET_BACK_S = 0.14
OFFSET_FWD_S = 0.18
THR_FRAC = 0.15


@dataclass
class Beat:
    r: int
    onset: int
    offset: int
    baseline: np.ndarray      # (12,)
    st: np.ndarray            # (12,)  J+60ms
    t_amp: np.ndarray         # (12,)
    t_end: Optional[int]
    p_onset: Optional[int]
    t_peak: Optional[int] = None


def _activity(sig: np.ndarray, fs: float) -> np.ndarray:
    """多导联 QRS 活动包络：|导数| 跨导联平均后平滑。"""
    d = np.abs(np.diff(sig, axis=0, prepend=sig[:1]))
    a = d.mean(axis=1)
    w = max(3, int(0.012 * fs))
    return np.convolve(a, np.ones(w) / w, mode="same")


def detect_rpeaks(sig: np.ndarray, fs: float = FS) -> Optional[np.ndarray]:
    """在 lead II 上检测 R 峰并细化；失败返回 None。"""
    x = sig[:, LEAD_INDEX["II"]]
    bp = bandpass(x[:, None], fs, *QRS_BAND, order=2)[:, 0]
    d = np.diff(bp, prepend=bp[0]) ** 2
    w = max(3, int(ENV_WIN_S * fs))
    env = np.convolve(d, np.ones(w) / w, mode="same")
    if not np.isfinite(env).all() or env.max() <= 0:
        return None
    peaks, _ = find_peaks(env, height=PEAK_HEIGHT_FRAC * env.max(),
                          distance=int(PEAK_MIN_DIST_S * fs))
    if len(peaks) < 3:
        return None
    # 细化到局部 |x| 最大处
    half = int(REFINE_S * fs)
    refined = []
    for p in peaks:
        lo, hi = max(0, p - half), min(len(x), p + half + 1)
        refined.append(lo + int(np.argmax(np.abs(x[lo:hi]))))
    r = np.unique(np.array(refined))
    if len(r) < 3:
        return None
    rr = np.diff(r) / fs
    if np.median(rr) < 0.3 or np.median(rr) > 2.0:
        return None
    if np.mean(rr < 0.3) > 0.3:
        return None
    return r


def delineate_beat(sig: np.ndarray, r: int, fs: float = FS,
                   act: Optional[np.ndarray] = None) -> Optional[Beat]:
    n = len(sig)
    if act is None:
        act = _activity(sig, fs)
    lo = max(0, r - int(ONSET_BACK_S * fs))
    hi = min(n, r + int(OFFSET_FWD_S * fs))
    if hi - lo < int(0.06 * fs):
        return None
    seg = act[lo:hi]
    peak_val = seg.max()
    if peak_val <= 0:
        return None
    thr = THR_FRAC * peak_val

    # onset：从 R 向前找最后一个低于阈值的位置
    onset = r
    for i in range(r, lo, -1):
        if act[i] < thr:
            onset = i
            break
    # offset：从 R 向后
    offset = r
    for i in range(r, hi):
        if act[i] < thr:
            offset = i
            break
    if offset - onset < int(0.04 * fs) or offset - onset > int(0.20 * fs):
        return None

    base_lo = max(0, r - int(0.20 * fs))
    base_hi = max(base_lo + 1, r - int(0.06 * fs))
    baseline = np.median(sig[base_lo:base_hi], axis=0)

    j = min(n - 1, offset + int(0.06 * fs))
    st = sig[j] - baseline

    t_lo = min(n - 1, r + int(0.08 * fs))
    t_hi = min(n, r + int(0.45 * fs))
    t_amp = np.zeros(sig.shape[1], dtype=np.float64)
    t_end = None
    t_peak_idx = None
    if t_hi - t_lo > int(0.1 * fs):
        # 平滑后找主峰（取跨导联 |偏离基线| 最大的位置，再在 lead II 上定幅值）
        seg_s = sig[t_lo:t_hi]
        w = max(3, int(0.02 * fs))
        kernel = np.ones(w) / w
        seg_f = np.apply_along_axis(lambda v: np.convolve(v, kernel, mode="same"), 0, seg_s)
        dev = np.abs(seg_f - baseline)
        score = dev.mean(axis=1)
        t_peak = int(np.argmax(score))
        t_amp = seg_f[t_peak] - baseline
        t_peak_idx = t_lo + t_peak
        after = np.abs(seg_f[t_peak:, LEAD_INDEX["II"]])
        ref = after[0] if after[0] > 0 else np.max(after)
        below = np.where(after < 0.15 * ref)[0]
        if len(below):
            t_end = t_lo + t_peak + int(below[0])
    # P 波（仅在 lead II 上做简单的峰检测；失败为 None）
    p_onset = None
    pw_lo = max(0, r - int(0.30 * fs))
    pw_hi = max(pw_lo + 1, r - int(0.06 * fs))
    if pw_hi - pw_lo > int(0.08 * fs):
        seg_p = sig[pw_lo:pw_hi, LEAD_INDEX["II"]]
        w = max(3, int(0.02 * fs))
        seg_p = np.convolve(seg_p, np.ones(w) / w, mode="same")
        base_p = np.median(sig[max(0, pw_lo - int(0.04 * fs)):pw_lo, LEAD_INDEX["II"]]) \
            if pw_lo > int(0.04 * fs) else np.median(seg_p[:5])
        amp = seg_p - base_p
        if amp.max() > 0.03:
            pk = int(np.argmax(amp))
            thr_p = 0.2 * amp[pk]
            o = pk
            while o > 0 and amp[o] > thr_p:
                o -= 1
            p_onset = pw_lo + o
    return Beat(r=r, onset=onset, offset=offset, baseline=baseline,
                st=st, t_amp=t_amp, t_end=t_end, p_onset=p_onset, t_peak=t_peak_idx)


def delineate_record(sig: np.ndarray, fs: float = FS) -> dict:
    """返回每条记录的搏动列表与失败信息。"""
    r = detect_rpeaks(sig, fs)
    if r is None:
        return {"rpeaks": np.array([]), "beats": [], "ok": False, "reason": "rpeak_failed"}
    act = _activity(sig, fs)
    beats = []
    for rr in r:
        b = delineate_beat(sig, int(rr), fs, act=act)
        if b is not None:
            beats.append(b)
    if len(beats) < 2:
        return {"rpeaks": r, "beats": beats, "ok": False, "reason": "delineation_failed"}
    return {"rpeaks": r, "beats": beats, "ok": True, "reason": ""}
