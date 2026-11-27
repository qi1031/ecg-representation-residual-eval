# -*- coding: utf-8 -*-
"""Phase 4.5A：Georgia 全部记录信号级审计（只读，不推理）。"""
from __future__ import annotations

import collections
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.ecgbase.io import (CANONICAL_LEADS, leads_match_canonical,  # noqa: E402
                            parse_header, read_matv4, verify_checksums)

G = Path(__file__).resolve().parents[1] / "data" / "raw" / "georgia"
R = ROOT / "reports"

rows, errors = [], []
for hp in sorted(G.glob("*.hea")):
    rid = hp.stem
    try:
        h = parse_header(hp)
        data, meta = read_matv4(hp.parent / h.file_names[0])
        shape_ok = data.shape == (h.n_sig, h.n_samples)
        dtype_ok = data.dtype == np.int16
        raw = np.ascontiguousarray(data.T) if shape_ok else None
        sha1 = hashlib.sha1(raw.astype("<i2").tobytes()).hexdigest() if shape_ok else None
        gains = np.asarray(h.gains)
        base = np.asarray(h.baselines)
        sig = ((raw.astype(np.float64) - base) / gains) if shape_ok else None
        zero_leads = int((np.abs(raw).max(axis=0) == 0).sum()) if shape_ok else None
        const_leads = int((raw.std(axis=0) == 0).sum()) if shape_ok else None
        sat = int((np.abs(raw.astype(np.int32)) >= 32767).sum()) if shape_ok else None
        chk = verify_checksums(h, raw) if shape_ok else None
        rows.append({
            "record_id": rid, "n_sig": h.n_sig, "fs": h.fs, "n_samples": h.n_samples,
            "duration_sec": round(h.duration_sec, 3),
            "lead_names": "|".join(h.lead_names),
            "leads_canonical": bool(leads_match_canonical(h.lead_names)),
            "lead_order_matches_ptbxl": tuple(h.lead_names) == CANONICAL_LEADS,
            "gain_unique": "|".join(f"{g:g}" for g in sorted(set(gains.tolist()))),
            "unit_unique": "|".join(sorted({str(u) for u in h.units})),
            "baseline_unique": "|".join(f"{b:g}" for b in sorted(set(base.tolist()))),
            "mat_type": meta["mat_type"], "mat_rows": meta["rows"], "mat_cols": meta["cols"],
            "shape_ok": bool(shape_ok), "dtype_ok": bool(dtype_ok),
            "raw_min": int(raw.min()) if shape_ok else None,
            "raw_max": int(raw.max()) if shape_ok else None,
            "mv_min": round(float(sig.min()), 4) if shape_ok else None,
            "mv_max": round(float(sig.max()), 4) if shape_ok else None,
            "all_finite": bool(np.isfinite(sig).all()) if shape_ok else None,
            "zero_leads": zero_leads, "constant_leads": const_leads,
            "saturated_samples": sat,
            "checksum_ok_all": bool(chk.all()) if shape_ok else None,
            "signal_sha1": sha1,
            "status": "ok" if (shape_ok and dtype_ok) else "bad_shape_or_dtype",
        })
    except Exception as exc:  # noqa: BLE001
        errors.append({"record_id": rid, "error": f"{type(exc).__name__}: {exc}"})

df = pd.DataFrame(rows)
df.to_csv(R / "phase4_5A_georgia_signal_records.csv", index=False, encoding="utf-8-sig")

dup = (df.dropna(subset=["signal_sha1"]).groupby("signal_sha1")["record_id"]
       .apply(list))
dup_groups = {k: v for k, v in dup.items() if len(v) > 1}
summary = {
    "n_headers": len(list(G.glob("*.hea"))),
    "n_audited_ok": int(len(df)),
    "n_errors": len(errors),
    "errors": errors[:50],
    "fs_counts": dict(collections.Counter(df.fs.tolist())),
    "duration_counts": dict(collections.Counter(df.duration_sec.tolist())),
    "n_sig_counts": dict(collections.Counter(df.n_sig.tolist())),
    "lead_order_counts": dict(collections.Counter(df.lead_names.tolist())),
    "all_leads_canonical": bool(df.leads_canonical.all()),
    "all_lead_order_exact_ptbxl": bool(df.lead_order_matches_ptbxl.all()),
    "gain_counts": dict(collections.Counter(df.gain_unique.tolist())),
    "unit_counts": dict(collections.Counter(df.unit_unique.tolist())),
    "baseline_counts": dict(collections.Counter(df.baseline_unique.tolist())),
    "shape_all_ok": bool(df.shape_ok.all()),
    "dtype_all_int16": bool(df.dtype_ok.all()),
    "finite_all": bool(df.all_finite.all()),
    "checksum_all_ok": bool(df.checksum_ok_all.all()),
    "n_records_with_zero_lead": int((df.zero_leads > 0).sum()),
    "n_records_with_constant_lead": int((df.constant_leads > 0).sum()),
    "n_records_with_saturation": int((df.saturated_samples > 0).sum()),
    "mv_min": float(df.mv_min.min()), "mv_max": float(df.mv_max.max()),
    "duplicate_signal_groups": len(dup_groups),
    "records_in_duplicate_groups": int(sum(len(v) for v in dup_groups.values())),
    "duplicate_groups_preview": list(dup_groups.values())[:30],
    "patient_id_field_present": False,
}
(R / "phase4_5A_georgia_signal_summary.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print("signal audit written")
