# -*- coding: utf-8 -*-
"""Phase 3 预注册：仅使用 folds 1–8 的既有日志确定最终训练规则；不触碰 fold 10。"""
from __future__ import annotations

import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.ecgbase.config import (dump_json, load_project_config,  # noqa: E402
                                sha256_file, sha256_tree)

cfg = load_project_config()

# ---------- 从 folds 1–8 日志推导固定规则（不看 fold 10）
p1 = json.loads((cfg.output_root / "metrics" / "run_manifest.json").read_text(encoding="utf-8"))
hgb_rules = {}
for task in ("MI", "CD"):
    for grp in ("A", "B", "A+B"):
        rows = [r for r in p1["runs"] if r["task"] == task and r["group"] == grp
                and r["model"] == "hgb"]
        flat = [json.dumps(p, sort_keys=True) for r in rows for p in r["chosen_params"]]
        best = Counter(flat).most_common(1)[0][0]
        hgb_rules[f"{task}|{grp}"] = json.loads(best)

p2 = pd.read_csv(ROOT / "outputs" / "phase2_c" / "metrics" / "run_log.csv")
corig_epochs = {}
for (task, model), grp in p2.groupby(["task", "model"]):
    corig_epochs[f"{task}|{model}"] = int(round(grp.best_epoch.median())) + 1

emb = pd.read_csv(ROOT / "outputs" / "phase2_dprime" / "metrics" / "embedding_manifest.csv")
emb = emb[emb.best_epoch >= 0]
bb_epochs = {}
for (task, arch), grp in emb.groupby(["task", "arch"]):
    bb_epochs[f"{task}|{arch}"] = int(round(grp.best_epoch.median())) + 1

heads = pd.read_csv(ROOT / "outputs" / "phase2_dprime" / "metrics" / "head_run_log.csv")
head_epochs = {}
for (task, arch, group), grp in heads.groupby(["task", "arch", "group"]):
    head_epochs[f"{task}|{arch}|{group}"] = int(round(grp.head_best_epoch.median())) + 1

# ---------- 需要锁定的文件
locked = {
    "configs/project.yaml": ROOT / "configs" / "project.yaml",
    "configs/phase1_mve.yaml": ROOT / "configs" / "phase1_mve.yaml",
    "configs/phase2.yaml": ROOT / "configs" / "phase2.yaml",
    "data/phase1/feature_dictionary.csv": cfg.data_root / "feature_dictionary.csv",
    "data/phase1/features_A.parquet": cfg.data_root / "features_A.parquet",
    "data/phase1/features_B.parquet": cfg.data_root / "features_B.parquet",
    "data/phase1/labels.parquet": cfg.data_root / "labels.parquet",
    "data/phase1/dl_signals.npy": cfg.data_root / "dl_signals.npy",
    "data/phase1/dl_index.parquet": cfg.data_root / "dl_index.parquet",
    "outputs/phase1_mve/metrics/frozen_protocol.json": cfg.output_root / "metrics" / "frozen_protocol.json",
    "outputs/phase2_c/metrics/frozen_protocol.json": ROOT / "outputs" / "phase2_c" / "metrics" / "frozen_protocol.json",
    "outputs/phase2_dprime/metrics/frozen_protocol.json": ROOT / "outputs" / "phase2_dprime" / "metrics" / "frozen_protocol.json",
    "reports/phase1_mve_report.md": ROOT / "reports" / "phase1_mve_report.md",
    "reports/phase2_c_report.md": ROOT / "reports" / "phase2_c_report.md",
    "reports/phase2_dprime_result.md": ROOT / "reports" / "phase2_dprime_result.md",
}
for t in ("MI", "CD"):
    for s in (20251019, 20251020, 20251021):
        locked[f"data/phase1/folds_{t}_seed{s}.csv"] = cfg.data_root / f"folds_{t}_seed{s}.csv"

prereg = {
    "study": "Phase 3 — final independent test on PTB-XL fold 10",
    "created_at": datetime.now().isoformat(timespec="seconds"),
    "status": "frozen_before_any_fold10_access",
    "question": "Do the Phase 1/2/2.2 conclusions generalize to the held-out fold 10?",
    "data": {
        "final_train": "PTB-XL folds 1-9",
        "final_test": "PTB-XL fold 10 (never used before)",
        "georgia": "not used for training/normalization/tuning/thresholds",
        "fold9": "now part of final training only; no further tuning based on it",
    },
    "models": {
        "traditional": {
            "A": {"model": "hgb", "params": hgb_rules["MI|A"]},
            "B": {"model": "hgb", "params": hgb_rules["MI|B"]},
            "A+B": {"model": "hgb", "params": hgb_rules["MI|A+B"]},
            "note": "Phase 1 冻结特征 + Phase 1 内层选择中出现次数最多的超参；不再搜索",
        },
        "deep_c_original": {
            "archs": ["resnet", "tcn"],
            "train_epochs": {k: v for k, v in corig_epochs.items()},
            "rule": "Phase 2 run_log 的 best_epoch 中位数 + 1（epoch 0 起算）",
        },
        "fusion": {
            "groups": ["C-only", "C+A+B"],
            "backbone_epochs": bb_epochs,
            "head_epochs": head_epochs,
            "rule": "Phase 2.2 embedding_manifest 的 backbone best_epoch 中位数 + 1；"
                    "head_run_log 的 head best_epoch 中位数 + 1",
            "shared_backbone": True,
        },
        "seeds": [20251019, 20251020, 20251021],
    },
    "thresholds": "每个模型在 folds 1-9 的训练预测上取 90% 特异度；fold 10 标签绝不参与",
    "metrics": ["auroc", "auprc", "sensitivity_at_90spec", "brier"],
    "bootstrap": {
        "unit": "patient", "reps": 1000, "paired": True,
        "seed_handling": "先报告每个 seed；汇总用三 seed 概率平均后的预测，"
                         "bootstrap 以患者为单位、同一重采样内对所有模型配对；"
                         "不把同一患者的三个 seed 预测视为独立样本",
        "p_format": "p < 0.002 when empirical p == 0",
    },
    "g4": {
        "historical": "Phase 2.2 已判定未通过，结果保留，不因 fold 10 修改",
        "fold10_analysis": "C+A+B vs C-only 仅作确认性分析：报告 ΔAUROC 与配对 95% CI，不重判历史门禁",
    },
    "primary_comparison": "MI + ResNet1D: C+A+B vs C-only",
    "secondary_comparisons": [
        "A+B (HGB) vs ResNet1D (MI)",
        "C-only ResNet1D vs C+A+B ResNet1D (MI)",
        "C-only TCN vs C+A+B TCN (MI)",
        "same set for CD",
        "ResNet1D vs TCN",
    ],
    "discipline": [
        "no fold10 access before freeze",
        "train and save all models before any fold10 prediction",
        "one-shot evaluation; no retuning/re-running",
        "report all seeds and all models; no cherry-picking",
        "do not reinterpret C-original vs C-only as A/B gain",
    ],
    "locked_sha256": {k: sha256_file(v) for k, v in locked.items()},
    "code_sha256": sha256_tree(ROOT / "src"),
}
dump_json(prereg, ROOT / "reports" / "phase3_final_test_preregistration.json")

L = []
L.append("# Phase 3 预注册：fold 10 最终独立测试\n")
L.append(f"- 日期：{datetime.now().strftime('%Y-%m-%d %H:%M')}｜状态：**冻结后训练与测试**")
L.append("- 训练：PTB-XL folds 1–9；测试：fold 10（此前从未用于训练/调参/阈值/架构选择）")
L.append("- 本文件与 `phase3_final_test_preregistration.json` 在**任何 fold 10 访问之前**生成。\n")
L.append("## 1. 最终训练规则（全部由 folds 1–8 的既有日志推导）\n")
L.append("### 1.1 传统模型（HGB）\n")
L.append("| 任务 | 组别 | 超参 |\n|---|---|---|")
for k, v in hgb_rules.items():
    t, g = k.split("|")
    L.append(f"| {t} | {g} | `{json.dumps(v, ensure_ascii=False)}` |")
L.append("\n> 规则：Phase 1 内层 3 折 × 5 外折 × 3 seeds 中出现次数最多的配置；不重新搜索。\n")
L.append("### 1.2 C-original（Phase 2 端到端）\n")
L.append("| 任务 | 架构 | 最终训练轮数 |\n|---|---|---|")
for k, v in corig_epochs.items():
    t, a = k.split("|")
    L.append(f"| {t} | {a} | {v} |")
L.append("\n> 规则：Phase 2 `run_log.csv` 的 best_epoch 中位数 + 1；不使用 fold 9/10 早停。\n")
L.append("### 1.3 C-only / C+A+B（Phase 2.2 冻结表示）\n")
L.append("| 任务 | 架构 | backbone 轮数 | C-only head 轮数 | C+A+B head 轮数 |\n|---|---|---|---|---|")
for task in ("MI", "CD"):
    for arch in ("resnet", "tcn"):
        L.append(f"| {task} | {arch} | {bb_epochs[f'{task}|{arch}']} | "
                 f"{head_epochs[f'{task}|{arch}|C-only']} | {head_epochs[f'{task}|{arch}|C+A+B']} |")
L.append("\n> C-only 与 C+A+B 共享同一个最终 backbone（folds 1–9），仅 head 输入不同。\n")
L.append("## 2. 阈值与评价\n")
L.append("- 阈值：folds 1–9 训练预测的 90% 特异度；**fold 10 标签绝不参与**。")
L.append("- 指标：AUROC、AUPRC、Sens@90%Spec、Brier；95% CI 用患者级配对 bootstrap（1,000 次）。")
L.append("- 三个 seed 分别报告；汇总用三 seed 概率平均，bootstrap 以患者为单位且同一次重采样内模型配对。")
L.append("- 不把同一患者的三个 seed 预测当作独立样本。\n")
L.append("## 3. 主要与次要比较\n")
L.append("- **主要**：MI + ResNet1D：`C+A+B vs C-only`（确认性）。")
L.append("- 次要：MI 的 A+B(HGB) vs ResNet1D；C-only vs C+A+B（TCN）；CD 重复；ResNet vs TCN。")
L.append("- **G4 历史判定不因 fold 10 改变**；fold 10 只报告 ΔAUROC 与配对 CI。\n")
L.append("## 4. 纪律\n")
L.append("- 冻结前不加载 fold 10 信号/标签，不查看 fold 10 预测。")
L.append("- 全部模型训练并保存后，才允许一次性运行 fold 10 预测。")
L.append("- 测试后不调参、不改特征、不换模型、不追加“独立测试”。")
L.append("- 报告所有 seed、所有模型；不只报告最好结果。\n")
L.append("## 5. 锁定文件（SHA256 见 JSON）\n")
L.append("| 文件 | SHA256（前 16 位） |\n|---|---|")
for k, v in prereg["locked_sha256"].items():
    L.append(f"| `{k}` | `{v[:16]}` |")
L.append(f"\n代码树哈希：`{prereg['code_sha256'][:16]}`\n")

(ROOT / "reports" / "phase3_final_test_preregistration.md").write_text("\n".join(L), encoding="utf-8")
print("prereg written; hgb rules:", hgb_rules)
print("corig epochs:", corig_epochs)
print("backbone epochs:", bb_epochs)
print("head epochs:", {k: v for k, v in head_epochs.items() if k.endswith("C-only") or k.endswith("C+A+B")})
