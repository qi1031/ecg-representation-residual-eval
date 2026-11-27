# -*- coding: utf-8 -*-
"""ECG 读取层（只读）。

来源：复制并改编自原动力学项目的 ``datasets/ecg_io.py``（2026-11-03 版本，301 行；
具体路径见 ``reports/phase0_data_reuse_audit.md``）。改动：
1. 增加 12 导联 / 500 Hz / 导联顺序 / 有限值的硬断言；
2. 增加 ``record_id`` 与 ``patient_id`` 透传，便于索引；
3. 不修改任何读取逻辑（PTB-XL ``.dat`` int16、Georgia MAT v4 列优先）；
4. 删除原项目中与审计报告耦合的字段。

原项目模块在 Phase 0 冒烟测试中通过（PTB-XL (5000,12)、Georgia (5000,12)）。
本文件只读原始数据，不写入数据目录。
"""
from __future__ import annotations

import hashlib
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

CANONICAL_LEADS: tuple[str, ...] = (
    "I", "II", "III", "aVR", "aVL", "aVF",
    "V1", "V2", "V3", "V4", "V5", "V6",
)

_MAT_V4_DTYPES = {0: "<f8", 10: "<f4", 20: "<i4", 30: "<i2", 40: "<u2", 50: "u1"}


@dataclass
class Header:
    path: Path
    record_name: str
    n_sig: int
    fs: float
    n_samples: int
    lead_names: List[str]
    file_names: List[str]
    format_codes: List[str]
    gains: List[float]
    baselines: List[float]
    units: List[Optional[str]]
    checksums: List[int]
    comments: List[str] = field(default_factory=list)
    raw_lines: List[str] = field(default_factory=list)

    @property
    def duration_sec(self) -> float:
        return self.n_samples / self.fs if self.fs else float("nan")


def _parse_gain_token(token: str) -> tuple[float, Optional[float], Optional[str]]:
    m = re.match(r"^(?P<gain>[0-9.+\-eE]+)(?:\((?P<base>[-0-9]+)\))?(?:/(?P<unit>\S+))?$", token)
    if not m:
        raise ValueError(f"无法解析 gain 字段: {token!r}")
    return (float(m.group("gain")),
            float(m.group("base")) if m.group("base") is not None else None,
            m.group("unit"))


def parse_header(path: str | Path) -> Header:
    path = Path(path)
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    comments = [ln[1:].strip() for ln in lines if ln.startswith("#")]
    sig_lines = [ln for ln in lines if not ln.startswith("#")]
    if not sig_lines:
        raise ValueError(f"头文件为空: {path}")
    rec = sig_lines[0].split()
    if len(rec) < 4:
        raise ValueError(f"记录行字段不足: {sig_lines[0]!r}")
    record_name, n_sig, fs, n_samples = rec[0], int(rec[1]), float(rec[2]), int(rec[3])
    if len(sig_lines) - 1 != n_sig:
        raise ValueError(f"信号行数({len(sig_lines) - 1})与 n_sig({n_sig}) 不一致: {path}")

    file_names, format_codes, gains, baselines, units = [], [], [], [], []
    checksums, lead_names = [], []
    for line in sig_lines[1:]:
        f = line.split()
        if len(f) < 9:
            raise ValueError(f"信号行字段不足: {line!r}")
        file_names.append(f[0])
        format_codes.append(f[1])
        gain, base, unit = _parse_gain_token(f[2])
        adc_zero = float(f[4])
        checksums.append(int(f[6]))
        gains.append(gain)
        baselines.append(base if base is not None else adc_zero)
        units.append(unit)
        lead_names.append(f[-1])

    return Header(path=path, record_name=record_name, n_sig=n_sig, fs=fs,
                  n_samples=n_samples, lead_names=lead_names, file_names=file_names,
                  format_codes=format_codes, gains=gains, baselines=baselines,
                  units=units, checksums=checksums, comments=comments, raw_lines=lines)


def read_matv4(path: str | Path) -> tuple[np.ndarray, dict]:
    path = Path(path)
    with path.open("rb") as fh:
        head = fh.read(20)
        if len(head) != 20:
            raise ValueError(f"MAT v4 头不足 20 字节: {path}")
        mtype, mrows, ncols, imagf, namelen = struct.unpack("<iiiii", head)
        if mtype not in _MAT_V4_DTYPES:
            raise ValueError(f"不支持的 MAT v4 类型代码 {mtype}: {path}")
        name = fh.read(namelen).split(b"\x00")[0].decode("ascii", errors="replace")
        dtype = np.dtype(_MAT_V4_DTYPES[mtype])
        payload = fh.read(mrows * ncols * dtype.itemsize)
    data = np.frombuffer(payload, dtype=dtype).reshape((mrows, ncols), order="F")
    return data, {"mat_type": mtype, "rows": mrows, "cols": ncols, "name": name}


def canonicalize_lead_names(names: Sequence[str]) -> List[str]:
    out = []
    for n in names:
        low = n.strip().lower()
        if low in ("avr", "avl", "avf"):
            out.append("a" + low[1:].upper())
        elif low.startswith("v") and low[1:].isdigit():
            out.append("V" + low[1:])
        else:
            out.append(n.strip().upper())
    return out


def leads_match_canonical(names: Sequence[str]) -> bool:
    return tuple(canonicalize_lead_names(names)) == CANONICAL_LEADS


def signal_sha1(raw: np.ndarray) -> str:
    arr = np.ascontiguousarray(raw, dtype="<i2")
    return hashlib.sha1(arr.tobytes()).hexdigest()


def verify_checksums(header: Header, raw: np.ndarray) -> np.ndarray:
    got = raw.astype(np.int64).sum(axis=0) % 65536
    expected = np.array([c % 65536 for c in header.checksums], dtype=np.int64)
    return got == expected


@dataclass
class SignalRecord:
    header: Header
    raw: np.ndarray
    signal: np.ndarray
    source: str
    record_id: str
    patient_id: Optional[int] = None

    @property
    def fs(self) -> float:
        return self.header.fs

    @property
    def duration_sec(self) -> float:
        return self.header.duration_sec


def read_ptbxl_record(header_path: str | Path, record_id: str | None = None,
                      patient_id: int | None = None, strict: bool = True) -> SignalRecord:
    header_path = Path(header_path)
    h = parse_header(header_path)
    if strict:
        if h.n_sig != 12:
            raise ValueError(f"期望 12 导联，实际 {h.n_sig}: {header_path}")
        if abs(h.fs - 500.0) > 1e-6:
            raise ValueError(f"期望 500 Hz，实际 {h.fs}: {header_path}")
        if not leads_match_canonical(h.lead_names):
            raise ValueError(f"导联顺序不符合规范: {h.lead_names}")
        if any(g <= 0 for g in h.gains):
            raise ValueError(f"非法 gain: {h.gains}")
    dat_path = header_path.parent / h.file_names[0]
    if not dat_path.exists():
        raise FileNotFoundError(f"数据文件缺失: {dat_path}")
    raw = np.fromfile(dat_path, dtype="<i2")
    expected = h.n_samples * h.n_sig
    if raw.size != expected:
        raise ValueError(f"数据长度不符: 期望 {expected}, 实际 {raw.size} ({dat_path})")
    raw = raw.reshape(h.n_samples, h.n_sig)
    gains = np.asarray(h.gains, dtype=np.float64)
    baselines = np.asarray(h.baselines, dtype=np.float64)
    signal = ((raw.astype(np.float64) - baselines) / gains).astype(np.float32)
    if strict and not np.isfinite(signal).all():
        raise ValueError(f"信号含非有限值: {dat_path}")
    return SignalRecord(header=h, raw=raw, signal=signal, source="ptbxl",
                        record_id=record_id or h.record_name, patient_id=patient_id)


def read_georgia_record(header_path: str | Path, gain_policy: str = "header",
                        record_id: str | None = None) -> SignalRecord:
    """Georgia 读取（本阶段只用于映射核验，不参与建模）。"""
    header_path = Path(header_path)
    h = parse_header(header_path)
    mat_path = header_path.parent / h.file_names[0]
    data, _ = read_matv4(mat_path)
    if data.shape != (h.n_sig, h.n_samples):
        raise ValueError(f"MAT 维度 {data.shape} 与头文件 ({h.n_sig}, {h.n_samples}) 不一致")
    if data.dtype != np.int16:
        raise ValueError(f"Georgia 期望 int16，实际 {data.dtype}")
    raw = np.ascontiguousarray(data.T)
    gains = np.asarray(h.gains, dtype=np.float64)
    if gain_policy == "ptb_scale":
        gains = np.full_like(gains, 1000.0)
    elif gain_policy != "header":
        raise ValueError(gain_policy)
    signal = ((raw.astype(np.float64) - np.asarray(h.baselines)) / gains).astype(np.float32)
    return SignalRecord(header=h, raw=raw, signal=signal, source="georgia",
                        record_id=record_id or h.record_name)
