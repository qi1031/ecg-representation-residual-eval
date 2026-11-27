# -*- coding: utf-8 -*-
"""Phase 4.5B：预测完整性与模型清单。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = ROOT / "outputs/phase4_5_georgia_cd"
R = ROOT / "reports"
CK = ROOT / "outputs/phase3_final_test/checkpoints"
MODELS = ["A-HGB", "B-HGB", "A+B-HGB", "C-original-ResNet1D", "C-original-TCN",
          "C-only-ResNet1D", "C-only-TCN", "C+A+B-ResNet1D", "C+A+B-TCN"]
SEEDS = (20251019, 20251020, 20251021)

long = pd.read_parquet(OUT / "predictions/georgia_cd_predictions_long.parquet")
lst = pd.read_csv(OUT / "manifests/final_test_list.csv", encoding="utf-8-sig")
meta = pd.read_csv(OUT / "preprocessed/feature_meta_georgia.csv", encoding="utf-8-sig")
fa = pd.read_parquet(OUT / "preprocessed/features_A_georgia.parquet")
fb = pd.read_parquet(OUT / "preprocessed/features_B_georgia.parquet")
asset = pd.read_csv(R / "phase4_5A1_frozen_asset_sha256.csv", encoding="utf-8-sig")

stats = {"n_records": len(lst), "n_long_rows": len(long), "models": {},
         "hgb_seed_max_abs_diff": {}, "deep_seed_max_abs_diff": {}}
for m in MODELS:
    sub = long[long.model_name == m]
    stats["models"][m] = {}
    for s in SEEDS:
        ss = sub[sub.seed == s]
        stats["models"][m][str(s)] = {
            "n": len(ss), "n_unique_records": int(ss.record_id.nunique()),
            "threshold": float(ss.frozen_threshold.iloc[0]),
            "prob_min": float(ss.predicted_probability.min()),
            "prob_max": float(ss.predicted_probability.max()),
            "prob_mean": float(ss.predicted_probability.mean()),
            "checkpoint_sha256": ss.checkpoint_sha256.iloc[0],
        }
    ps = [sub[sub.seed == s].set_index("record_id").loc[lst.record_id.astype(str),
          "predicted_probability"].to_numpy(float) for s in SEEDS]
    stats["deep_seed_max_abs_diff"][m] = float(max(
        np.abs(ps[0] - ps[1]).max(), np.abs(ps[0] - ps[2]).max(), np.abs(ps[1] - ps[2]).max()))
    if m.endswith("HGB"):
        stats["hgb_seed_max_abs_diff"][m] = stats["deep_seed_max_abs_diff"][m]

# 模型清单（9 模型 × 3 seed；附共享 backbone）
rows = []
for m in MODELS:
    for s in SEEDS:
        if m.endswith("HGB"):
            grp = {"A-HGB": "A", "B-HGB": "B", "A+B-HGB": "AB"}[m]
            fn = f"CD_{s}_{grp}_hgb.joblib"
            rows.append({"model_name": m, "seed": s, "architecture": "HGB",
                         "feature_group": m.replace("-HGB", ""), "file": fn,
                         "sha256": str(asset[(asset.file == fn)].sha256_manifest.iloc[0]),
                         "threshold": float(long[(long.model_name == m) &
                                                 (long.seed == s)].frozen_threshold.iloc[0]),
                         "norm_mean": "", "norm_std": "", "head_file": "",
                         "backbone_file": ""})
        elif m.startswith("C-original"):
            arch = "resnet" if "ResNet" in m else "tcn"
            fn = f"CD_{s}_Corig_{arch}.pt"
            rows.append({"model_name": m, "seed": s, "architecture": arch,
                         "feature_group": "C", "file": fn,
                         "sha256": str(asset[(asset.file == fn)].sha256_manifest.iloc[0]),
                         "threshold": float(long[(long.model_name == m) &
                                                 (long.seed == s)].frozen_threshold.iloc[0]),
                         "norm_mean": "checkpoint", "norm_std": "checkpoint",
                         "head_file": "", "backbone_file": ""})
        else:
            arch = "resnet" if "ResNet" in m else "tcn"
            grp = "C-only" if m.startswith("C-only") else "CAB"
            hf = f"CD_{s}_{grp}_{arch}_head.pt"
            bf = f"CD_{s}_fusion_bb_{arch}.pt"
            rows.append({"model_name": m, "seed": s, "architecture": arch,
                         "feature_group": "C-only" if grp == "C-only" else "C+A+B",
                         "file": hf,
                         "sha256": str(asset[(asset.file == hf)].sha256_manifest.iloc[0]),
                         "threshold": float(long[(long.model_name == m) &
                                                 (long.seed == s)].frozen_threshold.iloc[0]),
                         "norm_mean": "backbone", "norm_std": "backbone",
                         "head_file": hf, "backbone_file": bf})
inv = pd.DataFrame(rows)
inv.to_csv(R / "phase4_5B_georgia_model_inventory.csv", index=False, encoding="utf-8-sig")

stats["feature_A_ok"] = int(meta.ok_A.sum())
stats["feature_B_ok"] = int(meta.ok_B.sum())
stats["A_missing_records"] = int((meta.ok_A == 0).sum())
stats["A_nan_total"] = int(fa.isna().sum().sum())
stats["B_nan_total"] = int(fb.isna().sum().sum())
stats["A_missing_reason_counts"] = meta[meta.ok_A == 0].fail_reason.value_counts().to_dict()
stats["all_records_all_models"] = bool(
    all(stats["models"][m][str(s)]["n"] == len(lst) and
        stats["models"][m][str(s)]["n_unique_records"] == len(lst)
        for m in MODELS for s in SEEDS))
stats["n_models"] = len(MODELS)
stats["n_seeds"] = len(SEEDS)
(OUT / "manifests/prediction_integrity.json").write_text(
    json.dumps(stats, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
print(json.dumps({k: v for k, v in stats.items() if k != "models"},
                 ensure_ascii=False, indent=2, default=str))
