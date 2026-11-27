# -*- coding: utf-8 -*-
"""生成 D′ 冻结版预注册 JSON（含锁定文件 SHA256）。不训练。"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ecgbase.config import load_project_config, sha256_file  # noqa: E402

cfg = load_project_config()

locked = {
    "configs/phase2.yaml": ROOT / "configs" / "phase2.yaml",
    "configs/project.yaml": ROOT / "configs" / "project.yaml",
    "data/phase1/feature_dictionary.csv": cfg.data_root / "feature_dictionary.csv",
    "data/phase1/labels.parquet": cfg.data_root / "labels.parquet",
    "data/phase1/dl_index.parquet": cfg.data_root / "dl_index.parquet",
    "reports/phase2_dprime_preregistration.md": ROOT / "reports" / "phase2_dprime_preregistration.md",
    "data/phase2_1/dprime_pilot.json": cfg.data_root.parent / "phase2_1" / "dprime_pilot.json",
    "reports/phase2_1_split_integrity_audit.json": ROOT / "reports" / "phase2_1_split_integrity_audit.json",
    "reports/phase2_1_result_reaudit.json": ROOT / "reports" / "phase2_1_result_reaudit.json",
    "src/dprime/core.py": ROOT / "src" / "dprime" / "core.py",
    "tests/test_dprime.py": ROOT / "tests" / "test_dprime.py",
}
for t in ("MI", "CD"):
    for s in (20251019, 20251020, 20251021):
        locked[f"data/phase1/folds_{t}_seed{s}.csv"] = cfg.data_root / f"folds_{t}_seed{s}.csv"

prereg = {
    "study": "Phase 2.2 D′ — residual information of A/B features on frozen C representations",
    "created_at": datetime.now().isoformat(timespec="seconds"),
    "status": "frozen_before_training",
    "question": "Does C+A+B beat max(C-only, C-original) by >=0.01 AUROC with paired CI excluding 0?",
    "groups": ["C-only", "C+A", "C+B", "C+A+B"],
    "primary_group": "C+A+B",
    "reference_groups": ["C-only", "C-original"],
    "primary_task": "MI",
    "secondary_task": "CD",
    "labels": {"MI": "one-vs-rest (incl. old MI, not acute)", "CD": "one-vs-rest"},
    "backbone": {
        "architectures": ["resnet", "tcn"],
        "primary_arch": "resnet",
        "double_backbone": {
            "a": "train on P_inner_tr, early stop on P_inner_va; embeddings for head selection only",
            "b": "train on full P_tr for best_epoch(a); frozen; embeddings for final head",
            "head_transfer_between_a_and_b": "forbidden",
        },
        "embedding_dims": {"resnet": 256, "tcn": 64},
    },
    "fusion_inputs": {
        "resnet": {"C-only": 256, "C+A": 294, "C+B": 280, "C+A+B": 318},
        "tcn": {"C-only": 64, "C+A": 102, "C+B": 88, "C+A+B": 126},
        "A_std": 34, "B_std": 24, "A_raw_mV": 4,
        "raw_features": ["sokolow_lyon_mv", "cornell_mv", "st_max_abs_mv", "t_amp_max_abs_mv"],
        "raw_scale_mv": 5.0,
        "raw_scale_rationale": "PTB-XL per-lead max-abs p99 ~5.64 mV; 5 mV is a fixed physical constant, not fitted",
        "head": "Linear(d,128)-ReLU-Dropout(0.2)-Linear(128,1)",
    },
    "determinism": {
        "resnet": {"benchmark": False, "deterministic": True, "use_deterministic_algorithms": True},
        "tcn": {"benchmark": True, "deterministic": False, "use_deterministic_algorithms": False,
                "reason": "pilot: 266.1 ms/step deterministic vs 7.3 ms/step non-deterministic (36x)"},
        "cublas_workspace_config": ":4096:8",
        "declaration": "ResNet bitwise reproducible under fixed seed; TCN not bitwise reproducible",
    },
    "data": {
        "source": "PTB-XL records500 -> 250 Hz -> 0.5-40 Hz (Phase 2 cache)",
        "folds": "Phase 1/2 patient-level 5-fold, seeds 20251019/20/21",
        "fold9": "not used for training/selection; one-shot check only after freeze",
        "fold10": "never used",
        "georgia": "never used for training/tuning/thresholds",
    },
    "training": {
        "backbone_epochs": 25, "backbone_patience": 5, "backbone_lr": 0.001,
        "backbone_weight_decay": 0.0001, "backbone_batch": 64,
        "head_epochs": 200, "head_patience": 20, "head_lr": 0.001,
        "head_weight_decay": 0.0001, "head_batch": 256,
        "seeds": [20251019, 20251020, 20251021],
        "threshold": "90% specificity on outer-train predictions",
    },
    "metrics": ["auroc", "auprc", "sensitivity_at_90spec", "brier"],
    "bootstrap": {"unit": "patient", "reps": 1000, "paired": True, "p_resolution": 0.002,
                  "p_format": "p < 0.002 when empirical p == 0"},
    "gate_g4": {
        "formula": "delta_auroc = AUROC(C+A+B) - AUROC(stronger of C-only, C-original)",
        "criterion": "delta_auroc >= 0.01 AND paired 95% CI excludes 0",
        "no_threshold_change_after_results": True,
        "secondary_comparisons": ["vs C-only", "vs C-original", "vs A+B", "vs A", "vs B"],
    },
    "leakage_controls": [
        "A/B impute/clip/scale fit on P_inner_tr (selection) or P_tr (final) only",
        "backbone-a trained on P_inner_tr only; backbone-b on P_tr only",
        "head early stopping on P_inner_va with out-of-sample embeddings",
        "new head initialized for backbone-b; no weight transfer",
        "threshold from P_tr predictions only",
        "outer validation used once, for prediction only",
    ],
    "budget": {
        "backbone_a_runs": 60, "backbone_b_runs": 60, "head_runs": 240,
        "estimated_hours": 3.2, "gpu": "RTX 4060 Laptop 8 GB",
        "end_to_end_finetune": "not in this budget; requires separate registration",
    },
    "decision_rules": {
        "pass": "report residual information; proceed to ablation/interpretability",
        "fail": "report no pre-registered residual gain; do not stack further fusion",
        "worse": "report negative result; do not change gate",
    },
    "locked_sha256": {k: sha256_file(v) for k, v in locked.items()},
}

out = ROOT / "reports" / "phase2_dprime_preregistration.json"
out.write_text(json.dumps(prereg, ensure_ascii=False, indent=2), encoding="utf-8")
print("written", out, "| locked:", len(prereg["locked_sha256"]))
