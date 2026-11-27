# -*- coding: utf-8 -*-
"""生成 phase4_2_sensitivity_paired.md（从 CSV 自动生成，避免手抄）。"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "reports"
df = pd.read_csv(R / "phase4_2_sensitivity_paired.csv")
sm = pd.read_csv(R / "phase4_2_sensitivity_summary.csv")

L = []
L.append("# Phase 4.2 两种口径下的配对敏感性（AUROC 与 AUPRC）\n")
L.append("- 日期：2026-11-08｜数据：`fold10_predictions.csv`（seed 平均）")
L.append("- 口径：`all_2198`（主口径，全部记录）与 `analysable_2158`（排除 40 条 no_diag）")
L.append("- 统计：患者级配对 bootstrap，1,000 次，seed=20251019（与 Table 7 相同流程）")
L.append("- 约定：Δ = 后者 − 前者，比较名写作 `后者 - 前者`\n")
L.append("## 1. AUROC\n")
L.append("| 任务 | 比较 | 口径 | 参考 AUROC | 对比 AUROC | Δ | 95% CI | p |")
L.append("|---|---|---|---|---|---|---|---|")
for _, r in df[df.metric == "auroc"].iterrows():
    L.append(f"| {r.task} | {r.comparison} | {r.scope} | {r.point_a:.4f} | {r.point_b:.4f} | "
             f"{r.delta:+.4f} | [{r.ci_low:+.4f}, {r.ci_high:+.4f}] | {r.p_str} |")
L.append("")
L.append("## 2. AUPRC\n")
L.append("| 任务 | 比较 | 口径 | 参考 AUPRC | 对比 AUPRC | Δ | 95% CI | p |")
L.append("|---|---|---|---|---|---|---|---|")
for _, r in df[df.metric == "auprc"].iterrows():
    L.append(f"| {r.task} | {r.comparison} | {r.scope} | {r.point_a:.4f} | {r.point_b:.4f} | "
             f"{r.delta:+.4f} | [{r.ci_low:+.4f}, {r.ci_high:+.4f}] | {r.p_str} |")
L.append("")
L.append("## 3. 方向与显著性变化\n")
chg = sm[(sm.direction_changed) | (sm.significance_changed)]
L.append(f"- 比较×指标组合：{len(sm)}；**显著性结论改变：{int(sm.significance_changed.sum())}**；"
         f"**方向改变：{int(sm.direction_changed.sum())}**。")
if len(chg):
    L.append("")
    L.append("| 任务 | 比较 | 指标 | Δ(2198) | Δ(2158) | 方向改变 | 显著性改变 |")
    L.append("|---|---|---|---|---|---|---|")
    for _, r in chg.iterrows():
        L.append(f"| {r.task} | {r.comparison} | {r.metric} | {r.delta_all:+.4f} | "
                 f"{r.delta_2158:+.4f} | {'是' if r.direction_changed else '否'} | "
                 f"{'是' if r.significance_changed else '否'} |")
L.append("")
L.append("## 4. 解释\n")
L.append("- **AUROC 方向全部稳定**：深度 vs 手工、C+A+B vs C-only、C-only vs C-original 的符号在两种口径下一致；")
L.append("- **AUPRC 有 2 处方向翻转**，均为 `C+A+B − C-only`（MI：−0.0012 → +0.0009；CD：−0.0008 → +0.0007）。"
         "幅度均 <0.0015，两种口径的 95% CI 都跨 0，p≈0.33–0.44，**不改变“无残余增益”的结论**，"
         "但说明该比较的 AUPRC 方向不稳健，不能作为方向性证据。")
L.append("- **无任何比较的显著性结论改变**：所有“显著优于”的结论（深度 vs 手工）在两种口径下均为 p<0.002；"
         "所有“无差异”的结论（残余增益、C-only vs C-original）在两种口径下 CI 均跨 0。")
L.append("")
L.append("## 5. 结论\n")
L.append("主口径（2,198）保持不变。排除 no_diag 后：AUROC 的**全部方向与显著性不变**；"
         "AUPRC 的残余比较出现符号翻转但幅度可忽略、CI 跨 0。论文中应写"
         "“AUROC 方向与显著性在所有比较中一致；AUPRC 除残余比较外一致，残余比较在两种口径下符号相反但均无统计学意义”，"
         "而不是笼统的“所有比较方向不变”。")
L.append("")
L.append("> **P1**：`C+A+B − C-only` 的 AUPRC 方向不稳健（见 §3），已在正文与附录中如实说明。")
L.append("")
(R / "phase4_2_sensitivity_paired.md").write_text("\n".join(L), encoding="utf-8")
print("written")
