# -*- coding: utf-8 -*-
"""Phase 4.5A.1：66 个冻结资产 SHA-256 与 manifest 一致性。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
CK = ROOT / "outputs/phase3_final_test/checkpoints"
R = ROOT / "reports"
man = pd.read_csv(ROOT / "outputs/phase3_final_test/metrics/final_train_manifest.csv")


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


rows = []
for _, r in man.iterrows():
    task, seed, model = r.task, int(r.seed), r.model
    if model.endswith("-hgb"):
        grp = model.replace("-hgb", "").replace("A+B", "AB")
        path = CK / f"{task}_{seed}_{grp}_hgb.joblib"
    elif model.startswith("C-original-"):
        arch = model.split("-")[-1]
        path = CK / f"{task}_{seed}_Corig_{arch}.pt"
    elif model.startswith("fusion-backbone-"):
        arch = model.split("-")[-1]
        path = CK / f"{task}_{seed}_fusion_bb_{arch}.pt"
    elif model.startswith("C-only-"):
        arch = model.split("-")[-1]
        path = CK / f"{task}_{seed}_C-only_{arch}_head.pt"
    elif model.startswith("C+A+B-"):
        arch = model.split("-")[-1]
        path = CK / f"{task}_{seed}_CAB_{arch}_head.pt"
    else:
        raise ValueError(model)
    digest = sha(path) if path.exists() else None
    obj = None
    if path.exists() and path.suffix == ".pt":
        obj = torch.load(path, map_location="cpu", weights_only=False)
    elif path.exists():
        import joblib
        obj = joblib.load(path)
    rows.append({
        "task": task, "seed": seed, "model": model, "file": path.name,
        "exists": path.exists(), "sha256_current": digest,
        "sha256_manifest": r.sha256,
        "sha256_match": bool(digest and str(r.sha256).lower() == digest.lower()),
        "threshold_manifest": float(r.threshold),
        "threshold_checkpoint": float(obj["threshold"]) if obj is not None and "threshold" in obj else None,
        "has_norm": bool(obj is not None and "norm_mean" in obj and "norm_std" in obj),
        "has_preproc": bool(obj is not None and "preproc" in obj),
        "state_dict_present": bool(obj is not None and "state_dict" in obj),
    })
df = pd.DataFrame(rows)
df.to_csv(R / "phase4_5A1_frozen_asset_sha256.csv", index=False, encoding="utf-8-sig")
summary = {
    "n_assets": len(df), "n_existing": int(df.exists.sum()),
    "n_sha_match": int(df.sha256_match.sum()),
    "n_sha_mismatch": int((~df.sha256_match).sum()),
    "mismatches": df[~df.sha256_match][["task", "seed", "model", "file"]].to_dict("records"),
    "n_threshold_match": int((abs(df.threshold_manifest - df.threshold_checkpoint.fillna(-1)) < 1e-12).sum()),
    "n_missing": int((~df.exists).sum()),
}
(R / "phase4_5A1_frozen_asset_summary.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(summary, ensure_ascii=False, indent=2))
