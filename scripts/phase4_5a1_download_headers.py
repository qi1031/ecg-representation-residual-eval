# -*- coding: utf-8 -*-
"""下载 Challenge 2021 v1.0.3 官方 Georgia headers 到暂存目录（只读源）。"""
from __future__ import annotations

import concurrent.futures as cf
import hashlib
import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "data/phase4_5A1_georgia_header_staging"
SRC = STAGE / "source_archive"
EXT = STAGE / "extracted_headers"
CMP = STAGE / "comparison"
BASE = "https://physionet.org/files/challenge-2021/1.0.3/training/georgia"
for d in (SRC, EXT, CMP):
    d.mkdir(parents=True, exist_ok=True)

# 官方元数据
for name, url in (("SHA256SUMS.txt", "https://physionet.org/files/challenge-2021/1.0.3/SHA256SUMS.txt"),
                  ("LICENSE.txt", "https://physionet.org/files/challenge-2021/1.0.3/LICENSE.txt")):
    with urllib.request.urlopen(url, timeout=60) as r:
        (SRC / name).write_bytes(r.read())

ids = pd.read_csv(ROOT / "reports/phase4_5A_georgia_file_manifest.csv",
                  encoding="utf-8-sig").record_id.tolist()


def fetch(rid: str) -> dict:
    n = int(rid[1:])
    g = n // 1000 + 1 if n < 10000 else 11
    url = f"{BASE}/g{g}/{rid}.hea"
    outdir = EXT / f"g{g}"
    outdir.mkdir(parents=True, exist_ok=True)
    out = outdir / f"{rid}.hea"
    rec = {"record_id": rid, "url": url, "path": str(out.relative_to(ROOT)),
           "downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    try:
        with urllib.request.urlopen(url, timeout=60) as r:
            data = r.read()
            rec["http_status"] = r.status
        out.write_bytes(data)
        rec.update({"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
                    "ok": True})
    except Exception as exc:  # noqa: BLE001
        rec.update({"ok": False, "error": f"{type(exc).__name__}: {exc}",
                    "http_status": None, "bytes": None, "sha256": None})
    return rec


rows = []
with cf.ThreadPoolExecutor(max_workers=16) as ex:
    for rec in ex.map(fetch, ids):
        rows.append(rec)
df = pd.DataFrame(rows).sort_values("record_id")
df.to_csv(CMP / "header_download_manifest.csv", index=False, encoding="utf-8-sig")
summary = {"n_requested": len(ids), "n_ok": int(df.ok.sum()),
           "n_failed": int((~df.ok).sum()),
           "source": BASE, "version": "challenge-2021/1.0.3",
           "failed": df[~df.ok][["record_id", "url", "error"]].to_dict("records")}
(CMP / "header_download_summary.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print("downloaded", summary["n_ok"], "failed", summary["n_failed"])
