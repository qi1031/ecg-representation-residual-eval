# -*- coding: utf-8 -*-
"""Phase 4.5B：Georgia CD 输入预处理（只读原始数据，不拟合参数）。"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.ecgbase.io import (leads_match_canonical, parse_header,  # noqa: E402
                            read_matv4)
from src.ecgbase.preprocess import bandpass, resample_to_target  # noqa: E402
from src.features.delineate import delineate_record  # noqa: E402
from src.features.morphology import extract_morphology  # noqa: E402
from src.features.spec import A_SPEC, B_SPEC  # noqa: E402
from src.features.spectral import extract_spectral  # noqa: E402

OUT = ROOT / "outputs/phase4_5_georgia_cd"
PRE = OUT / "preprocessed"
PRE.mkdir(parents=True, exist_ok=True)
EXT = ROOT / "data/phase4_5A1_georgia_header_staging/extracted_headers"
G = Path(__file__).resolve().parents[1] / "data" / "raw" / "georgia"
A_COLS = [n for n, *_ in A_SPEC]
B_COLS = [n for n, *_ in B_SPEC]
FS = 250.0


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def gdir(rid: str) -> str:
    n = int(rid[1:])
    return f"g{n // 1000 + 1}"


def main() -> int:
    t0 = time.time()
    lst = pd.read_csv(OUT / "manifests/final_test_list.csv", encoding="utf-8-sig")
    assert len(lst) == 7464 and lst.record_id.is_unique
    n = len(lst)
    signal_mm = np.lib.format.open_memmap(PRE / "georgia_dl_signals.npy", mode="w+",
                                          dtype=np.float32, shape=(n, 12, 2500))
    fa = np.full((n, len(A_COLS)), np.nan, dtype=np.float64)
    fb = np.full((n, len(B_COLS)), np.nan, dtype=np.float64)
    meta = []

    for i, rid in enumerate(lst.record_id.astype(str), 1):
        hp = EXT / gdir(rid) / f"{rid}.hea"
        mp = G / f"{rid}.mat"
        h = parse_header(hp)
        if h.n_sig != 12 or abs(h.fs - 500.0) > 1e-9 or h.n_samples != 5000:
            raise AssertionError(f"header shape {rid}: {h.n_sig} {h.fs} {h.n_samples}")
        if not leads_match_canonical(h.lead_names):
            raise AssertionError(f"lead order {rid}: {h.lead_names}")
        gains = np.asarray(h.gains, dtype=np.float64)
        bases = np.asarray(h.baselines, dtype=np.float64)
        if not (np.all(gains == 1000.0) and np.all(bases == 0.0)):
            raise AssertionError(f"official gain/baseline {rid}")
        data, _ = read_matv4(mp)
        if data.shape != (12, 5000) or data.dtype != np.int16:
            raise AssertionError(f"mat shape {rid}: {data.shape} {data.dtype}")
        raw = np.ascontiguousarray(data.T)
        sig = ((raw.astype(np.float64) - bases) / gains).astype(np.float32)
        rs = resample_to_target(sig, 500.0, FS)
        if rs.shape != (2500, 12) or not np.isfinite(rs).all():
            raise AssertionError(f"resample {rid}")
        filt = bandpass(rs, FS, 0.5, 40.0, order=3)
        signal_mm[i - 1] = np.ascontiguousarray(filt.T, dtype=np.float32)

        ok_a = ok_b = 0
        fail = ""
        n_beats = 0
        try:
            bf = extract_spectral(rs, FS)
            fb[i - 1] = [bf[c] for c in B_COLS]
            ok_b = 1
        except Exception as exc:  # noqa: BLE001
            fail += f"|B:{type(exc).__name__}"
        try:
            delin = delineate_record(filt, FS)
            n_beats = len(delin["beats"])
            if delin["ok"]:
                af = extract_morphology(filt, FS, delin)
                fa[i - 1] = [af[c] for c in A_COLS]
                ok_a = 1
            else:
                fail += f"|A:{delin['reason']}"
        except Exception as exc:  # noqa: BLE001
            fail += f"|A:{type(exc).__name__}"
        meta.append({"record_id": rid, "ok_A": ok_a, "ok_B": ok_b,
                     "n_beats": n_beats, "fail_reason": fail,
                     "header_path": str(hp), "header_sha256": sha(hp),
                     "mat_sha256": sha(mp), "gain_unique": "1000.0",
                     "baseline_unique": "0.0", "n_samples": 2500,
                     "note": "B on raw 250 Hz; A/deep on 0.5-40 Hz"})
        if i % 500 == 0:
            print(f"{i}/{n} {time.time()-t0:.1f}s", flush=True)

    signal_mm.flush()
    pd.DataFrame(fa, columns=A_COLS).to_parquet(PRE / "features_A_georgia.parquet")
    pd.DataFrame(fb, columns=B_COLS).to_parquet(PRE / "features_B_georgia.parquet")
    md = pd.DataFrame(meta)
    md.to_parquet(PRE / "feature_meta_georgia.parquet")
    md.to_csv(PRE / "feature_meta_georgia.csv", index=False, encoding="utf-8-sig")
    manifest = {
        "n_records": n,
        "ok_A": int(md.ok_A.sum()), "ok_B": int(md.ok_B.sum()),
        "ok_A_rate": float(md.ok_A.mean()), "ok_B_rate": float(md.ok_B.mean()),
        "signal_shape": [n, 12, 2500], "signal_dtype": "float32",
        "signal_sha256": sha(PRE / "georgia_dl_signals.npy"),
        "features_A_sha256": sha(PRE / "features_A_georgia.parquet"),
        "features_B_sha256": sha(PRE / "features_B_georgia.parquet"),
        "feature_meta_sha256": sha(PRE / "feature_meta_georgia.parquet"),
        "A_cols": A_COLS, "B_cols": B_COLS,
        "gain": 1000.0, "baseline": 0.0,
        "pipeline": {
            "read": "official v1.0.3 header gain/baseline + local .mat int16",
            "resample": "resample_poly 500->250, kaiser beta=5",
            "A": "0.5-40 Hz Butterworth order 3 -> delineation -> morphology",
            "B": "raw 250 Hz resampled signal -> Welch/db4",
            "deep": "0.5-40 Hz Butterworth order 3 -> (12,2500) mV",
            "normalization_deferred": "checkpoint norm_mean/std applied at inference; no Georgia fit",
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT / "manifests/preprocessing_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
