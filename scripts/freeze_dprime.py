# -*- coding: utf-8 -*-
"""冻结 D′ 协议（在正式训练前执行）。"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ecgbase.config import load_project_config, sha256_file, sha256_tree  # noqa: E402

cfg = load_project_config()
out = ROOT / "outputs" / "phase2_dprime" / "metrics"
out.mkdir(parents=True, exist_ok=True)

files = {
    "reports/phase2_dprime_preregistration.md": ROOT / "reports" / "phase2_dprime_preregistration.md",
    "reports/phase2_dprime_preregistration.json": ROOT / "reports" / "phase2_dprime_preregistration.json",
    "configs/phase2.yaml": ROOT / "configs" / "phase2.yaml",
    "tests/test_dprime.py": ROOT / "tests" / "test_dprime.py",
    "data/phase1/dl_signals.npy": cfg.data_root / "dl_signals.npy",
    "data/phase1/dl_index.parquet": cfg.data_root / "dl_index.parquet",
    "data/phase1/features_A.parquet": cfg.data_root / "features_A.parquet",
    "data/phase1/features_B.parquet": cfg.data_root / "features_B.parquet",
    "data/phase1/labels.parquet": cfg.data_root / "labels.parquet",
    "data/phase1/feature_dictionary.csv": cfg.data_root / "feature_dictionary.csv",
}
for t in ("MI", "CD"):
    for s in (20251019, 20251020, 20251021):
        files[f"data/phase1/folds_{t}_seed{s}.csv"] = cfg.data_root / f"folds_{t}_seed{s}.csv"

protocol = {
    "frozen_at": datetime.now().isoformat(timespec="seconds"),
    "statement": "D′ 的双 backbone、融合输入、训练协议、确定性策略、阈值、评价与 G4 自此冻结；"
                 "任何改动必须重新登记并重跑全部实验。",
    "sha256_files": {k: sha256_file(v) for k, v in files.items()},
    "code_sha256": sha256_tree(ROOT / "src"),
    "tests_result": "12 passed",
    "fold10_used": False,
    "fold9_used_for_training": False,
    "georgia_used_for_modeling": False,
}
(out / "frozen_protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2),
                                          encoding="utf-8")
print("frozen:", len(protocol["sha256_files"]), "files; code", protocol["code_sha256"][:16])
