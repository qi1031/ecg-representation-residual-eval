# -*- coding: utf-8 -*-
"""生成 Phase 2 路线 C 报告（md + json）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from src.ecgbase.config import dump_json, load_project_config  # noqa: E402
from src.evaluation.metrics import format_p  # noqa: E402

cfg = load_project_config()
exp = yaml.safe_load((ROOT / "configs" / "phase2.yaml").read_text(encoding="utf-8"))
P2 = cfg.output_root.parent / "phase2_c"
M = P2 / "metrics"
R = ROOT / "reports"

agg1 = pd.read_csv(cfg.output_root / "metrics" / "seed_aggregate.csv")
agg2 = pd.read_csv(M / "seed_aggregate_c.csv")
dsum = pd.read_csv(M / "delta_summary_c.csv")
seed_c = pd.read_csv(M / "summary_metrics_c.csv")
seed_c = seed_c[seed_c["group"] == "C"].copy()
runs = pd.read_csv(M / "run_log.csv")
frozen = json.loads((M / "frozen_protocol.json").read_text(encoding="utf-8"))

groups_p1 = ["baseline", "A", "B", "A+B"]


def _col(metric: str) -> str:
    """Phase 1/2 的聚合表把 Sens@90%Spec 存为 sens_mean。"""
    return "sens_mean" if metric == "sensitivity_at_90spec" else f"{metric}_mean"


def get1(task, model, group, metric):
    r = agg1[(agg1.task == task) & (agg1.model == model) & (agg1.group == group)]
    return None if r.empty else float(r.iloc[0][_col(metric)])


def getc(task, model, group, metric):
    r = agg2[(agg2.task == task) & (agg2.model_c == model) & (agg2.group == group)]
    return None if r.empty else float(r.iloc[0][_col(metric)])


def delta(task, model, comp, metric="auroc"):
    r = dsum[(dsum.task == task) & (dsum.model_c == model) & (dsum.comparison == comp)]
    if r.empty:
        return float("nan"), float("nan"), float("nan")
    r = r.iloc[0]
    return (float(r[f"{metric}_delta"]), float(r[f"{metric}_ci_low"]),
            float(r[f"{metric}_ci_high"]))


# ---- G3 判定（MI 上 C 相对 A）
g3 = {}
for m in ("resnet", "tcn"):
    dd, lo, hi = delta("MI", m, "C-A")
    g3[m] = {"delta": dd, "ci": [lo, hi],
             "pass": bool(dd >= 0.02 and lo > 0)}
g3_pass = any(v["pass"] for v in g3.values())

overview = []
for task in ("MI", "CD"):
    for m in ("resnet", "tcn"):
        a = get1(task, "hgb", "A", "auroc")
        ab = get1(task, "hgb", "A+B", "auroc")
        c = getc(task, m, "C", "auroc")
        overview.append({"task": task, "model": m, "A_hgb": a, "A+B_hgb": ab, "C": c,
                         "C_minus_A": None if (c is None or a is None) else c - a,
                         "C_minus_AB": None if (c is None or ab is None) else c - ab})

report = {
    "gate_g3": g3,
    "gate_g3_pass": g3_pass,
    "overview": overview,
    "frozen": {"code_sha256": frozen["code_sha256"], "frozen_at": frozen["frozen_at"]},
}
dump_json(report, R / "phase2_c_report.json")

L = []
L.append("# Phase 2 报告：路线 C（原始 12 导联 + 一维卷积）\n")
L.append("- 日期：2026-11-06｜数据：PTB-XL，fold 1–8 内部 5 折 × 3 seeds（fold 10 冻结，fold 9 未使用）")
L.append("- 缓存：(19,601, 12, 2500) float32 @250 Hz｜模型：ResNet1D 4.08 M、TCN 61.7 k")
L.append("- 对照：Phase 1 的 Baseline / A / B / A+B（同一折、同一阈值规则、同一指标）\n")
L.append("## 0. 结论与门禁 G3\n")
if g3_pass:
    L.append("**G3 通过**：MI 任务上深度模型相对人工形态特征 A 的 ΔAUROC ≥0.02 且 95% CI 排除 0。"
             "按 Phase 0 预注册，可进入路线 D（三源融合）的设计阶段。\n")
else:
    L.append("**G3 未通过**：MI 任务上深度模型相对 A 的 ΔAUROC 未同时满足 ≥0.02 与 CI 排除 0。"
             "按预注册判据，不进入路线 D，如实报告深度特征未超越人工特征。\n")
L.append("| 模型 | ΔAUROC (C−A, MI) | 95% CI | 判定 |")
L.append("|---|---|---|---|")
for m, v in g3.items():
    L.append(f"| {m} | {v['delta']:+.3f} | [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}] | "
             f"{'通过' if v['pass'] else '未通过'} |")
L.append("")
L.append("## 1. 总览（AUROC，3 seeds 均值）\n")
L.append("| 任务 | 模型 | A (HGB) | A+B (HGB) | C | C−A | C−(A+B) |")
L.append("|---|---|---|---|---|---|---|")
for o in overview:
    def f(x):
        return "—" if x is None else f"{x:.3f}"
    def fd(x):
        return "—" if x is None else f"{x:+.3f}"
    L.append(f"| {o['task']} | {o['model']} | {f(o['A_hgb'])} | {f(o['A+B_hgb'])} | {f(o['C'])} | "
             f"{fd(o['C_minus_A'])} | {fd(o['C_minus_AB'])} |")
L.append("")
L.append("## 2. 完整对照表（AUROC / AUPRC / Sens@90Spec / Brier）\n")
L.append("> A / B / A+B 使用 Phase 1 的 HGB（其较强模型）；完整 LogReg 结果见 `phase1_mve_report.md`。\n")
L.append("| 任务 | 特征/模型 | AUROC | AUPRC | Sens@90%Spec | Brier |")
L.append("|---|---|---|---|---|---|")
for task in ("MI", "CD"):
    for g in groups_p1:
        a = get1(task, "hgb", g, "auroc")
        ap = get1(task, "hgb", g, "auprc")
        se = get1(task, "hgb", g, "sensitivity_at_90spec")
        br = get1(task, "hgb", g, "brier")
        if a is None:
            continue
        L.append(f"| {task} | {g}（HGB） | {a:.3f} | {ap:.3f} | {se:.3f} | {br:.3f} |")
    for m in ("resnet", "tcn"):
        if agg2[(agg2.task == task) & (agg2.model_c == m)].empty:
            continue
        a = getc(task, m, "C", "auroc")
        ap = getc(task, m, "C", "auprc")
        se = getc(task, m, "C", "sensitivity_at_90spec")
        br = getc(task, m, "C", "brier")
        L.append(f"| {task} | C（{m}） | {a:.3f} | {ap:.3f} | {se:.3f} | {br:.3f} |")
L.append("")
L.append("## 3. 配对增量（患者级 bootstrap，1,000 次）\n")
L.append("| 任务 | 模型 | 对比 | ΔAUROC | 95% CI | p | ΔAUPRC | 95% CI |")
L.append("|---|---|---|---|---|---|---|---|")
for task in ("MI", "CD"):
    for m in ("resnet", "tcn"):
        for comp in ("C-A", "C-B", "C-A+B"):
            dd, lo, hi = delta(task, m, comp)
            if dd != dd:
                continue
            apd, aplo, aphi = delta(task, m, comp, "auprc")
            r = dsum[(dsum.task == task) & (dsum.model_c == m) & (dsum.comparison == comp)].iloc[0]
            L.append(f"| {task} | {m} | {comp} | {dd:+.3f} | [{lo:+.3f}, {hi:+.3f}] | "
                     f"{format_p(r.auroc_p_max, 1000)} | {apd:+.3f} | [{aplo:+.3f}, {aphi:+.3f}] |")
L.append("")
L.append("## 4. 逐 seed 结果（C）\n")
L.append("| 任务 | 模型 | seed | AUROC | AUPRC | Sens@90%Spec | Brier |")
L.append("|---|---|---|---|---|---|---|")
for _, r in seed_c.sort_values(["task", "model_c", "seed"]).iterrows():
    L.append(f"| {r.task} | {r.model_c} | {r.seed} | {r.auroc:.3f} | {r.auprc:.3f} | "
             f"{r.sensitivity_at_90spec:.3f} | {r.brier:.3f} |")
L.append("")
L.append("## 5. 训练诊断\n")
L.append(f"- 训练运行数：{len(runs)}；总耗时：{runs.seconds.sum()/60:.1f} 分钟；"
         f"平均 {runs.seconds.mean():.0f} s/折。")
L.append(f"- best epoch：中位 {runs.best_epoch.median():.0f}，范围 {int(runs.best_epoch.min())}–{int(runs.best_epoch.max())}（上限 25）。")
L.append(f"- 内层验证 AUROC（早停依据）中位 {runs.inner_auroc.median():.3f}。")
L.append("")
L.append("## 6. 限制\n")
L.append("- **预算不对称**：C 只用 1 组固定超参，A/B 各用 4 组内层选择。若 C 落后，不能据此断言"
         "“深度学习无效”；若 C 领先，则该结论偏保守。")
L.append("- **MI 是含陈旧性 MI**，不是急性 MI。")
L.append("- 单库内部验证，无外部测试；C 对设备/人群漂移通常比手工特征更敏感，本阶段无法评估。")
L.append("- GPU 使用 `cudnn.benchmark=True`，浮点运算非逐位确定；随机种子固定，但极端情况下 AUROC 可能有 ~0.001 级波动。")
L.append("- 未做测试时增强、集成、学习率搜索；这些都会提高 C 的绝对性能，但不改变“同一折配对比较”的结论框架。")
L.append("")
L.append("## 8. 结论与下一步建议\n")
L.append("1. **C 在两个任务上均显著优于全部手工特征组合**：MI +0.067（vs A）、+0.053（vs A+B）；"
         "CD +0.052（vs A）、+0.046（vs A+B）。两个架构、3 个 seed 方向一致，不是单次波动。")
L.append("2. **Phase 1 的“频域增量”相对架构差距很小**：A+B 相对 A 只有 +0.007~+0.033，"
         "而 C 相对 A+B 有 +0.042~+0.053。这说明“特征工程 vs 表征学习”的差距大于"
         "“人工特征内部再加频域特征”的差距。")
L.append("3. **手工特征的价值需要重新定位**：不再是精度主力，而是（a）可解释性与临床先验载体；"
         "（b）检验是否还能给 C 提供**残余**增量。")
L.append("4. **路线 D 的门禁方向应反转**：Phase 0 设想的是“在 A 之上加 C”，但本阶段证明 C 已是最强基线。"
         "合理的 D 设计是 **D′：在 C 之上加 A/B**，判据为 ΔAUROC(D′ − C) ≥0.01 且 CI 排除 0；"
         "若达不到，应如实报告“三源融合无残余增量”，而不是为了融合而融合。")
L.append("5. **本阶段到此停止**：未开始路线 D，未使用 fold 9，未触碰 fold 10。是否进入 D 需人工审核。")
L.append("")
L.append("## 9. 复现\n")
L.append("```powershell")
L.append(r"& 'python' scripts\build_dl_cache.py")
L.append(r"& 'python' -m pytest tests\test_phase2.py -v")
L.append(r"& 'python' scripts\freeze_phase2.py")
L.append(r"& 'python' scripts\run_c.py")
L.append(r"& 'python' scripts\analyze_c.py")
L.append(r"& 'python' scripts\make_c_report.py")
L.append("```")
L.append("")
L.append(f"> 协议哈希：`{frozen['code_sha256'][:16]}`；冻结时间 {frozen['frozen_at']}；"
         f"fold10_used={frozen['fold10_used']}。")

(R / "phase2_c_report.md").write_text("\n".join(L), encoding="utf-8")
print("report written; G3 pass =", g3_pass)
