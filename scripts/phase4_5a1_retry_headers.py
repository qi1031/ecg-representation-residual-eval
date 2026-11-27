# -*- coding: utf-8 -*-
"""重试缺失/失败的官方 Georgia headers。"""
from __future__ import annotations

import concurrent.futures as cf
import hashlib
import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "data/phase4_5A1_georgia_header_staging"
EXT = STAGE / "extracted_headers"
CMP = STAGE / "comparison"
man = pd.read_csv(CMP / "header_download_manifest.csv", encoding="utf-8-sig")
todo = man[~man.ok].record_id.tolist()


def fetch(rid: str) -> dict:
    n = int(rid[1:])
    g = n // 1000 + 1 if n < 10000 else 11
    url = f"https://physionet.org/files/challenge-2021/1.0.3/training/georgia/g{g}/{rid}.hea"
    out = EXT / f"g{g}" / f"{rid}.hea"
    last = None
    for attempt in range(6):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=90) as r:
                data = r.read()
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(data)
            return {"record_id": rid, "ok": True, "bytes": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(), "attempts": attempt + 1}
        except Exception as exc:  # noqa: BLE001
            last = f"{type(exc).__name__}: {exc}"
            time.sleep(2 + attempt * 2)
    return {"record_id": rid, "ok": False, "error": last}


rows = []
with cf.ThreadPoolExecutor(max_workers=4) as ex:
    for rec in ex.map(fetch, todo):
        rows.append(rec)
retry = pd.DataFrame(rows)
retry.to_csv(CMP / "header_download_retry.csv", index=False, encoding="utf-8-sig")
now = datetime.now(timezone.utc).isoformat(timespec="seconds")
summary = {"retry_utc": now, "n_todo": len(todo),
           "n_ok": int(retry.ok.sum()), "n_failed": int((~retry.ok).sum()),
           "failed": retry[~retry.ok].to_dict("records")}
(CMP / "header_download_retry_summary.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print("retry", summary["n_ok"], "failed", summary["n_failed"])
