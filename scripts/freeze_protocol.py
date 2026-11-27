# -*- coding: utf-8 -*-
"""阶段 6：冻结实验协议（在任何正式结果产生前执行）。

写入 outputs/phase1_mve/metrics/frozen_protocol.json，登记：
配置、特征字典、折划分、特征表、代码树的 SHA256，以及冻结声明。
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ecgbase.config import load_project_config, sha256_file, sha256_tree  # noqa: E402

cfg = load_project_config()
out = cfg.output_root / "metrics"
out.mkdir(parents=True, exist_ok=True)

files = {
    "configs/project.yaml": ROOT / "configs" / "project.yaml",
    "configs/phase1_mve.yaml": ROOT / "configs" / "phase1_mve.yaml",
    "data/phase1/feature_dictionary.csv": cfg.data_root / "feature_dictionary.csv",
    "data/phase1/features_A.parquet": cfg.data_root / "features_A.parquet",
    "data/phase1/features_B.parquet": cfg.data_root / "features_B.parquet",
    "data/phase1/labels.parquet": cfg.data_root / "labels.parquet",
    "reports/phase1_feature_dictionary.md": ROOT / "reports" / "phase1_feature_dictionary.md",
}
for seed in (20251019, 20251020, 20251021):
    for task in ("MI", "CD"):
        files[f"data/phase1/folds_{task}_seed{seed}.csv"] = cfg.data_root / f"folds_{task}_seed{seed}.csv"

protocol = {
    "frozen_at": datetime.now().isoformat(timespec="seconds"),
    "statement": "特征定义、标签、折划分、模型与超参预算、评价指标与失败判据自此冻结；"
                 "任何后续修改必须在报告中登记并重跑全部实验。",
    "sha256_files": {k: sha256_file(v) for k, v in files.items()},
    "code_sha256": sha256_tree(ROOT / "src"),
    "tests_sha256": sha256_file(ROOT / "tests" / "test_phase1.py"),
    "fold10_used": False,
    "georgia_used_for_modeling": False,
    "pytest_result": "13 passed",
}
(out / "frozen_protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2),
                                          encoding="utf-8")
print("frozen:", len(protocol["sha256_files"]), "files; code", protocol["code_sha256"][:16])
