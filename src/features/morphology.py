# -*- coding: utf-8 -*-
"""A 组：人工形态特征（约 35 个）。"""
from __future__ import annotations

import numpy as np

from src.features.spec import A_SPEC

FS = 250.0
LI = {name: i for i, name in enumerate(
    ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"])}


def _nanmed(a) -> float:
    a = np.asarray(a, dtype=np.float64)
    a = a[np.isfinite(a)]
    return float(np.median(a)) if a.size else float("nan")


def _axis(x: float, y: float) -> float:
    if not np.isfinite(x) or not np.isfinite(y):
        return float("nan")
    if abs(x) < 1e-9 and abs(y) < 1e-9:
        return float("nan")
    return float(np.degrees(np.arctan2(y, x)))


def extract_morphology(sig: np.ndarray, fs: float, delin: dict) -> dict:
    beats = delin["beats"]
    rpeaks = delin["rpeaks"]
    if not delin["ok"] or len(beats) < 2:
        raise ValueError(f"delineation not ok: {delin.get('reason')}")

    rr = np.diff(rpeaks).astype(np.float64) / fs
    hr = 60.0 / np.median(rr) if len(rr) else np.nan

    qrs_dur, qt, pr, tpt = [], [], [], []
    r_amp, s_amp, q_amp, area, st, tamp = [], [], [], [], [], []
    for b in beats:
        lo, hi = b.onset, b.offset + 1
        win = sig[lo:hi]
        r_amp.append(win.max(axis=0) - b.baseline)
        s_amp.append(win.min(axis=0) - b.baseline)
        qwin = sig[lo:b.r + 1]
        q_amp.append(qwin.min(axis=0) - b.baseline)
        area.append((win - b.baseline).sum(axis=0) / fs)
        st.append(b.st)
        tamp.append(b.t_amp)
        qrs_dur.append((b.offset - b.onset) / fs * 1000.0)
        if b.t_end is not None:
            qt.append((b.t_end - b.onset) / fs * 1000.0)
            if b.t_peak is not None:
                tpt.append((b.t_end - b.t_peak) / fs * 1000.0)
        if b.p_onset is not None:
            pr.append((b.onset - b.p_onset) / fs * 1000.0)

    # 生理有效范围过滤（固定规则，写死在定义中）
    qrs_dur = [x for x in qrs_dur if 40.0 <= x <= 200.0]
    qt = [x for x in qt if 200.0 <= x <= 600.0]
    pr = [x for x in pr if 60.0 <= x <= 400.0]
    tpt = [x for x in tpt if 40.0 <= x <= 250.0]

    r_amp = np.median(np.vstack(r_amp), axis=0)
    s_amp = np.median(np.vstack(s_amp), axis=0)
    q_amp = np.median(np.vstack(q_amp), axis=0)
    area = np.median(np.vstack(area), axis=0)
    st = np.median(np.vstack(st), axis=0)
    tamp = np.median(np.vstack(tamp), axis=0)

    qt_ms = _nanmed(qt)
    rr_mean_s = float(np.mean(rr))
    lead_std = sig.std(axis=0)

    feats = {
        "hr_bpm": float(hr),
        "rr_mean_ms": float(rr_mean_s * 1000.0),
        "rr_sd_ms": float(np.std(rr) * 1000.0),
        "rr_rmssd_ms": float(np.sqrt(np.mean(np.diff(rr) ** 2)) * 1000.0) if len(rr) > 1 else float("nan"),
        "qrs_dur_ms": _nanmed(qrs_dur),
        "qt_ms": qt_ms,
        "qtc_bazett_ms": qt_ms / np.sqrt(rr_mean_s) if np.isfinite(qt_ms) and rr_mean_s > 0 else float("nan"),
        "pr_ms": _nanmed(pr),
        "qrs_axis_deg": _axis(area[LI["I"]], area[LI["aVF"]]),
        "t_axis_deg": _axis(tamp[LI["I"]], tamp[LI["aVF"]]),
        "sokolow_lyon_mv": float(-s_amp[LI["V1"]] + max(r_amp[LI["V5"]], r_amp[LI["V6"]])),
        "cornell_mv": float(r_amp[LI["aVL"]] - s_amp[LI["V3"]]),
        "st_max_abs_mv": float(np.max(np.abs(st))),
        "st_elev_leads": float(np.sum(st >= 0.1)),
        "st_dep_leads": float(np.sum(st <= -0.1)),
        "t_amp_max_abs_mv": float(np.max(np.abs(tamp))),
        "t_inv_leads": float(np.sum(tamp <= -0.1)),
        "tpeak_tend_ms": _nanmed(tpt),
        "lead_std_mean_mv": float(np.mean(lead_std)),
        "lead_std_max_mv": float(np.max(lead_std)),
        "r_amp_max_mv": float(np.max(r_amp)),
        "s_amp_min_mv": float(np.min(s_amp)),
        "qrs_amp_range_mv": float(np.max(r_amp) - np.min(s_amp)),
        "qrs_area_mean_mv": float(np.mean(np.abs(area))),
        "r_v5_mv": float(r_amp[LI["V5"]]),
        "s_v1_mv": float(s_amp[LI["V1"]]),
        "r_avl_mv": float(r_amp[LI["aVL"]]),
        "q_iii_mv": float(q_amp[LI["III"]]),
        "q_avf_mv": float(q_amp[LI["aVF"]]),
        "t_ii_mv": float(tamp[LI["II"]]),
        "t_v2_mv": float(tamp[LI["V2"]]),
        "t_v5_mv": float(tamp[LI["V5"]]),
        "st_v2_mv": float(st[LI["V2"]]),
        "st_v5_mv": float(st[LI["V5"]]),
    }
    expected = [n for n, *_ in A_SPEC]
    if list(feats.keys()) != expected:
        raise AssertionError(f"A 特征与 spec 不一致: {set(feats) ^ set(expected)}")
    return feats
