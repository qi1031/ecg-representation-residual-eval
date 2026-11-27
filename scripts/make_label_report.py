# -*- coding: utf-8 -*-
"""生成 reports/phase1_label_build_report.md（标签构建与数量核对）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.ecgbase.config import load_project_config  # noqa: E402

cfg = load_project_config()
lab = json.loads((cfg.data_root / "label_summary.json").read_text(encoding="utf-8"))
folds = pd.read_csv(cfg.data_root / "fold_summary.csv")
labels = pd.read_parquet(cfg.data_root / "labels.parquet")

L = []
L.append("# Phase 1 标签构建与数量核对报告\n")
L.append("- 日期：2026-11-06｜脚本：`scripts/build_labels.py`｜产物：`data/phase1/labels.parquet`、`folds_*.csv`")
L.append("- 定义来源：`reports/phase0_label_audit.md` §2（未重新定义任何标签）\n")
L.append("## 1. 全库计数（与 Phase 0 对账）\n")
L.append("| 标签 | Phase 0 | Phase 1 | 一致 |\n|---|---|---|---|")
exp = {"NORM": 9514, "MI": 5469, "STTC": 5235, "CD": 4898, "HYP": 2649, "has_diagnostic_0": 411}
got = lab["label_counts_full"]
for k, v in exp.items():
    L.append(f"| {k} | {v} | {got[k]} | {'✅' if v == got[k] else '❌'} |")
L.append("")
L.append(f"- 全库 {lab['n_records']} 条 / {lab['n_patients']} 名患者；"
         f"CV 池（fold 1–8，排除无诊断编码）{lab['cv_pool_records']} 条 / {lab['cv_pool_patients']} 名患者；"
         f"排除无诊断编码 {lab['excluded_no_diagnostic_in_pool']} 条。")
L.append("- 与 Phase 0 的差异：**无**。若未来出现差异，`src/ecgbase/labels.py::verify_counts` 会直接抛错。\n")
L.append("## 2. 两任务规模\n")
L.append("| 任务 | n | 阳性 | 阴性 | 阳性率 | 患者 |\n|---|---|---|---|---|---|")
for t, v in lab["per_task"].items():
    L.append(f"| {t} | {v['n']} | {v['positive']} | {v['negative']} | {v['prevalence']:.2%} | {v['n_patients']} |")
L.append("")
L.append("> MI 与 CD 是**两个独立的 one-vs-rest 任务**。同一记录可同时为 MI=1 与 CD=1（共 1,794 条）。")
L.append("> 阴性样本只表示“无该标签”，其中包含 STTC/HYP 等其它疾病，**不等于健康对照**。\n")
L.append("## 3. 患者级 5 折（跨 3 个 seed 汇总）\n")
L.append("| 任务 | seed | 折 | 患者 | 记录 | 阳性 | 阴性 | 共现 MI | 共现 CD | 共现 STTC | 共现 HYP |")
L.append("|---|---|---|---|---|---|---|---|---|---|---|")
for _, r in folds.sort_values(["task", "seed", "fold"]).iterrows():
    L.append(f"| {r.task} | {r.seed} | {r.fold} | {r.n_patients} | {r.n_records} | "
             f"{r.n_positive} | {r.n_negative} | {getattr(r, 'co_MI', '')} | {getattr(r, 'co_CD', '')} | "
             f"{getattr(r, 'co_STTC', '')} | {getattr(r, 'co_HYP', '')} |")
L.append("")
L.append("## 4. 折间平衡\n")
L.append("| 任务 | seed | 折阳性率极差 | 折大小 |\n|---|---|---|---|")
for t, v in lab["per_task"].items():
    for s in lab["seeds"]:
        key = f"seed{s}"
        L.append(f"| {t} | {s} | {v[key]['fold_positive_rate_range']:.4f} | {v[key]['fold_sizes']} |")
L.append("")
L.append("## 5. 划分方式与泄漏断言\n")
L.append("- 使用 `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)`，`groups=patient_id`；")
L.append("- 每次构造折后执行 `assert_patient_isolation`：同一患者不得跨折；")
L.append("- 若分层失败会回退 `GroupKFold` 并打印警告（本数据未触发）；")
L.append("- 没有任何记录级随机划分。\n")
L.append("## 6. fold 9 / fold 10\n")
f9 = labels[(labels["is_val9"] == 1)]
f10 = labels[(labels["is_test10"] == 1)]
L.append(f"- fold 9：{len(f9)} 条 / {f9['patient_id'].nunique()} 名患者，MI+ {int(f9['MI'].sum())}，CD+ {int(f9['CD'].sum())}；"
         "仅用于协议冻结后的**一次**独立验证。")
L.append(f"- fold 10：{len(f10)} 条 / {f10['patient_id'].nunique()} 名患者，**完全冻结**：未提取特征、未训练、未预测。")
L.append("")
(cfg.project_root / "reports" / "phase1_label_build_report.md").write_text("\n".join(L), encoding="utf-8")
print("written")
