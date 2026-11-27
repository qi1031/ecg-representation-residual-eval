# -*- coding: utf-8 -*-
"""校验下载的官方 headers 与官方 SHA256SUMS 一致。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "data/phase4_5A1_georgia_header_staging"
EXT = STAGE / "extracted_headers"
CMP = STAGE / "comparison"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


official = {}
for line in (STAGE / "source_archive/SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
    parts = line.split()
    if len(parts) >= 2 and "training/georgia/" in parts[-1] and parts[-1].endswith(".hea"):
        official[parts[-1]] = parts[0].lower()

rows = []
for p in sorted(EXT.glob("g*/*.hea")):
    rid = p.stem
    n = int(rid[1:])
    g = n // 1000 + 1 if n < 10000 else 11
    key = f"training/georgia/g{g}/{rid}.hea"
    local = sha(p)
    rows.append({"record_id": rid, "official_key": key,
                 "sha256_local": local, "sha256_official": official.get(key),
                 "match": bool(official.get(key) == local)})
df = pd.DataFrame(rows)
df.to_csv(CMP / "header_sha256_vs_official.csv", index=False, encoding="utf-8-sig")
summary = {"n_downloaded": len(df), "n_official_hea_entries": len(official),
           "n_match": int(df.match.sum()), "n_mismatch": int((~df.match).sum()),
           "n_missing_official": int(df.sha256_official.isna().sum()),
           "mismatches": df[~df.match][["record_id", "sha256_local", "sha256_official"]].head(20).to_dict("records")}
(CMP / "header_sha256_vs_official_summary.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({k: v for k, v in summary.items() if k != "mismatches"},
                 ensure_ascii=False, indent=2))
