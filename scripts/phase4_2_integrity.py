# -*- coding: utf-8 -*-
"""Phase 4.2 任务5：关键文件 SHA-256 清单，并与已有冻结协议中的哈希比对。"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.ecgbase.config import load_project_config  # noqa: E402

cfg = load_project_config()
P3 = ROOT / "outputs" / "phase3_final_test"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


files = {
    "fold10_predictions": P3 / "predictions/fold10_predictions.csv",
    "fold10_metrics": P3 / "metrics/fold10_metrics.csv",
    "fold10_deltas": P3 / "metrics/fold10_deltas.csv",
    "fold10_prediction_manifest": P3 / "metrics/fold10_prediction_manifest.json",
    "final_train_summary": P3 / "metrics/final_train_summary.json",
    "final_train_manifest": P3 / "metrics/final_train_manifest.csv",
    "labels": cfg.data_root / "labels.parquet",
    "dl_index": cfg.data_root / "dl_index.parquet",
    "features_A": cfg.data_root / "features_A.parquet",
    "features_B": cfg.data_root / "features_B.parquet",
}
for t in ("MI", "CD"):
    for s in (20251019, 20251020, 20251021):
        files[f"folds_{t}_seed{s}"] = cfg.data_root / f"folds_{t}_seed{s}.csv"
for p in sorted((P3 / "checkpoints").glob("*")):
    files[f"checkpoint/{p.name}"] = p

rows = []
for key, p in files.items():
    rows.append({"key": key, "path": cfg.rel(p), "bytes": p.stat().st_size,
                 "mtime": datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="seconds"),
                 "sha256": sha(p)})
df = pd.DataFrame(rows)
df.to_csv(ROOT / "reports" / "phase4_2_integrity_manifest.csv", index=False, encoding="utf-8-sig")

# 与既有冻结协议比对
comparisons = []
for proto in [ROOT / "outputs/phase1_mve/metrics/frozen_protocol.json",
              ROOT / "outputs/phase2_c/metrics/frozen_protocol.json",
              ROOT / "outputs/phase2_dprime/metrics/frozen_protocol.json",
              P3 / "metrics/frozen_protocol.json"]:
    if not proto.exists():
        continue
    d = json.loads(proto.read_text(encoding="utf-8"))
    for k, v in d.get("sha256_files", {}).items():
        target = ROOT / k if not Path(k).is_absolute() else Path(k)
        if target.exists():
            cur = sha(target)
            comparisons.append({"protocol": cfg.rel(proto), "file": k,
                                "hash_in_protocol": v, "hash_now": cur,
                                "match": v == cur})

cmp_df = pd.DataFrame(comparisons)
cmp_df.to_csv(ROOT / "reports" / "phase4_2_integrity_comparison.csv", index=False, encoding="utf-8-sig")
print(f"manifest files: {len(df)}; checkpoints: {(df.key.str.startswith('checkpoint/')).sum()}")
print(f"protocol comparisons: {len(cmp_df)}; mismatches: {int((~cmp_df.match).sum()) if len(cmp_df) else 0}")
if len(cmp_df):
    print(cmp_df[~cmp_df.match].to_string(index=False))
