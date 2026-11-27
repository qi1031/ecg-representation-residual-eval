# -*- coding: utf-8 -*-
import json
import re
import urllib.request
from pathlib import Path

base = "https://physionet.org/files/challenge-2021/1.0.3/training/georgia/"
out = {}
for g in range(1, 12):
    url = f"{base}g{g}/"
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            html = r.read().decode("utf-8", "replace")
        hrefs = re.findall(r'href="([^"]+)"', html)
        out[f"g{g}"] = {"status": 200, "bytes": len(html),
                        "n_hea": sum(h.endswith(".hea") for h in hrefs),
                        "n_mat": sum(h.endswith(".mat") for h in hrefs),
                        "first": hrefs[:8]}
    except Exception as exc:  # noqa: BLE001
        out[f"g{g}"] = {"error": f"{type(exc).__name__}: {exc}"}
Path("data/phase4_5A1_georgia_header_staging/comparison/georgia_subdirs.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print("written")
