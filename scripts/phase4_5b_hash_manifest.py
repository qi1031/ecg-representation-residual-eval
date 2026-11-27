# -*- coding: utf-8 -*-
"""生成 Phase 4.5B 交付物 SHA-256 清单。"""
from __future__ import annotations

import hashlib
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/phase4_5_georgia_cd"
R = ROOT / "reports"
DEST = R / "phase4_5B_georgia_manifest_sha256.txt"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


files = [
    R / "phase4_5B_georgia_inference_report.md",
    R / "phase4_5B_georgia_metric_summary.csv",
    R / "phase4_5B_georgia_pairwise_comparison.csv",
    R / "phase4_5B_georgia_calibration_report.md",
    R / "phase4_5B_georgia_prediction_integrity.md",
    R / "phase4_5B_georgia_paper_update_plan.md",
    R / "phase4_5B_georgia_submission_readiness.md",
    R / "phase4_5B_georgia_preprocessing_audit.md",
    R / "phase4_5B_georgia_model_inventory.csv",
    R / "phase4_5B_georgia_vs_fold10.csv",
    R / "phase4_5B_georgia_bootstrap_draws.csv",
    OUT / "predictions/georgia_cd_predictions_long.csv",
    OUT / "predictions/georgia_cd_predictions_long.parquet",
    OUT / "predictions/georgia_cd_predictions_wide.csv",
    OUT / "metrics/georgia_cd_metric_summary.csv",
    OUT / "metrics/georgia_cd_pairwise_comparison.csv",
    OUT / "bootstrap/georgia_cd_bootstrap_draws.csv",
    OUT / "manifests/final_test_list.csv",
    OUT / "manifests/preflight.json",
    OUT / "manifests/preprocessing_manifest.json",
    OUT / "manifests/predictions_manifest.json",
    OUT / "manifests/prediction_integrity.json",
    OUT / "manifests/cd_model_asset_check.csv",
    OUT / "manifests/head_dim_check.csv",
    OUT / "manifests/hgb_dim_check.csv",
    OUT / "manifests/cd_inference_model_inventory.csv",
    OUT / "preprocessed/features_A_georgia.parquet",
    OUT / "preprocessed/features_B_georgia.parquet",
    OUT / "preprocessed/feature_meta_georgia.parquet",
    OUT / "preprocessed/feature_meta_georgia.csv",
    OUT / "preprocessed/georgia_dl_signals.npy",
    ROOT / "scripts/phase4_5b_preflight.py",
    ROOT / "scripts/phase4_5b_preprocess.py",
    ROOT / "scripts/phase4_5b_infer.py",
    ROOT / "scripts/phase4_5b_metrics.py",
    ROOT / "scripts/phase4_5b_pairwise.py",
    ROOT / "scripts/phase4_5b_fold10_compare.py",
    ROOT / "scripts/phase4_5b_integrity.py",
]
lines = [f"# Phase 4.5B manifest SHA-256",
         f"# generated: {datetime.now().isoformat(timespec='seconds')}",
         "# path\tbytes\tsha256"]
for p in files:
    assert p.exists(), p
    lines.append(f"{p.relative_to(ROOT).as_posix()}\t{p.stat().st_size}\t{sha(p)}")
DEST.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines[:4]))
print(f"wrote {DEST} ({len(lines)-3} entries)")
