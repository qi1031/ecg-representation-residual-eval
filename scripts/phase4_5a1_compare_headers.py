# -*- coding: utf-8 -*-
"""Phase 4.5A.1：逐记录/逐导联比较本地与官方 v1.0.3 headers。"""
from __future__ import annotations

import collections
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.ecgbase.io import parse_header, read_matv4  # noqa: E402

G = Path(__file__).resolve().parents[1] / "data" / "raw" / "georgia"
STAGE = ROOT / "data/phase4_5A1_georgia_header_staging"
EXT = STAGE / "extracted_headers"
CMP = STAGE / "comparison"
R = ROOT / "reports"


def off_path(rid: str) -> Path:
    n = int(rid[1:])
    g = n // 1000 + 1 if n < 10000 else 11
    return EXT / f"g{g}" / f"{rid}.hea"


def parse_official(p: Path):
    lines = [ln for ln in p.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    rec = lines[0].split()
    rows = []
    for ln in lines[1:]:
        if ln.startswith("#"):
            continue
        f = ln.split()
        gain = float(f[2].split("(")[0].split("/")[0])
        base = 0.0
        m = re.search(r"\(([-0-9]+)\)", f[2])
        if m:
            base = float(m.group(1))
        rows.append({"file": f[0], "fmt": f[1], "gain": gain, "base": base,
                     "adc_zero": float(f[4]), "init": int(f[5]), "checksum": int(f[6]),
                     "adc_res": int(f[3]), "lead": f[-1]})
    return {"record": rec[0], "n_sig": int(rec[1]), "fs": float(rec[2]),
            "n_samples": int(rec[3]), "leads": rows}


records, leads = [], []
for hp in sorted(G.glob("*.hea")):
    rid = hp.stem
    op = off_path(rid)
    if not op.exists():
        records.append({"record_id": rid, "official_exists": False})
        continue
    lh = parse_header(hp)
    oh = parse_official(op)
    data, meta = read_matv4(hp.parent / lh.file_names[0])
    raw = np.ascontiguousarray(data.T)
    sum_mod = (raw.astype(np.int64).sum(axis=0) % 65536).astype(int)
    rec = {"record_id": rid, "official_exists": True,
           "local_record_name": lh.record_name, "official_record_name": oh["record"],
           "fs_local": lh.fs, "fs_official": oh["fs"],
           "n_samples_local": lh.n_samples, "n_samples_official": oh["n_samples"],
           "n_sig_local": lh.n_sig, "n_sig_official": oh["n_sig"],
           "leads_local": "|".join(lh.lead_names), "leads_official": "|".join([x["lead"] for x in oh["leads"]]),
           "leads_equal": lh.lead_names == [x["lead"] for x in oh["leads"]],
           "file_equal": lh.file_names == [x["file"] for x in oh["leads"]],
           "fs_equal": lh.fs == oh["fs"], "n_samples_equal": lh.n_samples == oh["n_samples"]}
    records.append(rec)
    for i, ol in enumerate(oh["leads"]):
        lg = lh.gains[i] if i < len(lh.gains) else None
        lb = lh.baselines[i] if i < len(lh.baselines) else None
        leads.append({
            "record_id": rid, "lead_index": i + 1,
            "lead_local": lh.lead_names[i], "lead_official": ol["lead"],
            "gain_local": lg, "gain_official": ol["gain"],
            "baseline_local": lb, "baseline_official": ol["base"],
            "adc_zero_local": None, "adc_zero_official": ol["adc_zero"],
            "adc_res_local": 16, "adc_res_official": ol["adc_res"],
            "fmt_local": lh.format_codes[i], "fmt_official": ol["fmt"],
            "checksum_local_header": lh.checksums[i],
            "checksum_official_header": ol["checksum"],
            "checksum_computed_local_raw": int(sum_mod[i]),
            "official_checksum_matches_local_raw": bool(ol["checksum"] % 65536 == sum_mod[i] % 65536),
            "local_checksum_matches_local_raw": bool(lh.checksums[i] % 65536 == sum_mod[i] % 65536),
        })
pd.DataFrame(records).to_csv(CMP / "header_record_comparison.csv", index=False,
                             encoding="utf-8-sig")
pd.DataFrame(leads).to_csv(R / "phase4_5A1_header_comparison.csv", index=False,
                           encoding="utf-8-sig")

la = pd.DataFrame(leads)
ra = pd.DataFrame(records)
summary = {
    "n_local_headers": len(list(G.glob("*.hea"))),
    "n_official_headers_found": int(ra.official_exists.sum()) if "official_exists" in ra else 0,
    "n_missing_official": int((~ra.official_exists).sum()) if "official_exists" in ra else None,
    "n_extra_official": None,
    "record_name_examples": {"local": ra.local_record_name.iloc[0], "official": ra.official_record_name.iloc[0]},
    "fs_mismatch": int((~ra.fs_equal).sum()) if "fs_equal" in ra else None,
    "n_samples_mismatch": int((~ra.n_samples_equal).sum()) if "n_samples_equal" in ra else None,
    "lead_order_mismatch": int((~ra.leads_equal).sum()) if "leads_equal" in ra else None,
    "file_name_mismatch": int((~ra.file_equal).sum()) if "file_equal" in ra else None,
    "gain_pairs": {f"{a}->{b}": v for (a, b), v in collections.Counter(zip(la.gain_local, la.gain_official)).items()},
    "baseline_pairs": {f"{a}->{b}": v for (a, b), v in collections.Counter(zip(la.baseline_local, la.baseline_official)).items()},
    "fmt_pairs": {f"{a}->{b}": v for (a, b), v in collections.Counter(zip(la.fmt_local, la.fmt_official)).items()},
    "n_leads_compared": len(la),
    "n_official_checksum_matches_raw": int(la.official_checksum_matches_local_raw.sum()),
    "n_local_checksum_matches_raw": int(la.local_checksum_matches_local_raw.sum()),
    "n_lead_name_mismatch": int((la.lead_local != la.lead_official).sum()),
}
(CMP / "header_comparison_summary.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
