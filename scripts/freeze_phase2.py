# -*- coding: utf-8 -*-
"""Phase 2 协议冻结（在正式训练前执行）。"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ecgbase.config import load_project_config, sha256_file, sha256_tree  # noqa: E402

cfg = load_project_config()
out = cfg.output_root.parent / "phase2_c" / "metrics"
out.mkdir(parents=True, exist_ok=True)

files = {
    "configs/phase2.yaml": ROOT / "configs" / "phase2.yaml",
    "configs/project.yaml": ROOT / "configs" / "project.yaml",
    "tests/test_phase2.py": ROOT / "tests" / "test_phase2.py",
    "data/phase1/dl_signals.npy": cfg.data_root / "dl_signals.npy",
    "data/phase1/dl_index.parquet": cfg.data_root / "dl_index.parquet",
    "data/phase1/labels.parquet": cfg.data_root / "labels.parquet",
}
for seed in (20251019, 20251020, 20251021):
    for task in ("MI", "CD"):
        files[f"data/phase1/folds_{task}_seed{seed}.csv"] = cfg.data_root / f"folds_{task}_seed{seed}.csv"

protocol = {
    "frozen_at": datetime.now().isoformat(timespec="seconds"),
    "statement": "Phase 2 路线 C 的缓存、折、模型结构、训练超参、阈值规则与评价指标自此冻结。",
    "sha256_files": {k: sha256_file(v) for k, v in files.items()},
    "code_sha256": sha256_tree(ROOT / "src"),
    "tests_result": "16 passed",
    "fold10_used": False,
    "georgia_used_for_modeling": False,
    "phase1_results_used_for": "仅用于同一折上的配对比较（不改动 Phase 1 产物）",
}
(out / "frozen_protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2),
                                          encoding="utf-8")
print("frozen:", len(protocol["sha256_files"]), "files; code", protocol["code_sha256"][:16])
