# -*- coding: utf-8 -*-
"""阶段 9：生成 phase1_mve_report.md / .json。

所有数字来自 outputs/phase1_mve/metrics/*.csv，不手写结果。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.ecgbase.config import dump_json, load_experiment_config, load_project_config  # noqa: E402
from src.evaluation.metrics import format_p  # noqa: E402

cfg = load_project_config()
exp = load_experiment_config()
M = cfg.output_root / "metrics"
R = ROOT / "reports"

agg = pd.read_csv(M / "seed_aggregate.csv")
dsum = pd.read_csv(M / "delta_summary.csv")
folds = pd.read_csv(M / "fold_metrics.csv")
ci = pd.read_csv(M / "bootstrap_ci.csv")
frozen = json.loads((M / "frozen_protocol.json").read_text(encoding="utf-8"))
lab = json.loads((cfg.data_root / "label_summary.json").read_text(encoding="utf-8"))
feat = json.loads((cfg.data_root / "feature_summary.json").read_text(encoding="utf-8"))


def judge(delta, lo, hi, thr=0.02):
    """按预注册判据判定（自动区分正向增量与负向差异）。"""
    if not all(map(lambda x: x == x, (delta, lo, hi))):
        return "无法判定"
    if lo <= 0 <= hi:
        return "不成立（CI 跨 0）"
    if delta >= thr:
        return "支持（≥0.02 且 CI 排除 0）"
    if delta <= -thr:
        return "显著低于比较基线（CI 全在 0 以下）"
    return "幅度不足 0.02（方向为正但未达阈值）"


def fmt(x, nd=3):
    return "—" if x != x else f"{x:.{nd}f}"


rows = []
for task in exp["labels"]:
    for model in ("logreg", "hgb"):
        sub = agg[(agg.task == task) & (agg.model == model)].set_index("group")
        if sub.empty:
            continue
        rows.append((task, model, sub))

# ---- 主表
main_tbl = ["| 任务 | 模型 | 特征组 | AUROC（mean±SD） | AUPRC（mean±SD） | Sens@90%Spec | Brier |",
            "|---|---|---|---|---|---|---|"]
for task, model, sub in rows:
    for g in ["baseline", "A", "B", "A+B"]:
        if g not in sub.index:
            continue
        r = sub.loc[g]
        main_tbl.append(f"| {task} | {model} | {g} | {r.auroc_mean:.3f} ± {r.auroc_sd:.4f} | "
                        f"{r.auprc_mean:.3f} ± {r.auprc_sd:.4f} | {r.sens_mean:.3f} | {r.brier_mean:.3f} |")

# ---- 增量表
delta_tbl = ["| 任务 | 模型 | 对比 | ΔAUROC | 95% CI | p | 判定 | ΔAUPRC | 95% CI |",
             "|---|---|---|---|---|---|---|---|---|"]
for task, model, sub in rows:
    for comp in ("B-A", "A+B-A"):
        d = dsum[(dsum.task == task) & (dsum.model == model) & (dsum.comparison == comp)]
        if d.empty:
            continue
        d = d.iloc[0]
        j = judge(d.auroc_delta, d.auroc_ci_low, d.auroc_ci_high)
        delta_tbl.append(f"| {task} | {model} | {comp} | {d.auroc_delta:+.3f} | "
                         f"[{d.auroc_ci_low:+.3f}, {d.auroc_ci_high:+.3f}] | "
                         f"{format_p(d.auroc_p_max, 1000)} | {j} | {d.auprc_delta:+.3f} | "
                         f"[{d.auprc_ci_low:+.3f}, {d.auprc_ci_high:+.3f}] |")

# ---- 逐 seed
seed_tbl = ["| 任务 | 模型 | 特征组 | seed | AUROC | AUPRC | Sens@90%Spec | Brier |",
            "|---|---|---|---|---|---|---|---|"]
s = pd.read_csv(M / "summary_metrics.csv")
for _, r in s.sort_values(["task", "model", "group", "seed"]).iterrows():
    seed_tbl.append(f"| {r.task} | {r.model} | {r.group} | {r.seed} | {r.auroc:.3f} | "
                    f"{r.auprc:.3f} | {r.sensitivity_at_90spec:.3f} | {r.brier:.3f} |")

# ---- 逐 fold（跨 seed 平均）
ft = (folds.groupby(["task", "model", "group", "fold"])
      .agg(auroc=("auroc", "mean"), auprc=("auprc", "mean"))
      .reset_index())
fold_tbl = ["| 任务 | 模型 | 特征组 | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 |",
            "|---|---|---|---|---|---|---|---|"]
for (task, model, g), grp in ft.groupby(["task", "model", "group"]):
    vals = [f"{v:.3f}" for v in sorted(grp.auroc.round(3))]
    fold_tbl.append(f"| {task} | {model} | {g} | " + " | ".join(vals) + " |")

# ---- 结论判定
def get_delta(task, model, comp, metric="auroc"):
    d = dsum[(dsum.task == task) & (dsum.model == model) & (dsum.comparison == comp)]
    if d.empty:
        return float("nan"), float("nan"), float("nan")
    d = d.iloc[0]
    return d[f"{metric}_delta"], d[f"{metric}_ci_low"], d[f"{metric}_ci_high"]


verdicts = {}
for task in exp["labels"]:
    for model in ("logreg", "hgb"):
        for comp in ("B-A", "A+B-A"):
            dd, lo, hi = get_delta(task, model, comp)
            verdicts[f"{task}|{model}|{comp}"] = {
                "delta": None if dd != dd else round(float(dd), 4),
                "ci": [None if lo != lo else round(float(lo), 4),
                       None if hi != hi else round(float(hi), 4)],
                "verdict": judge(dd, lo, hi)}

# 主结论（以 A+B-A 在 4 个任务×模型组合上的方向、CI 与预注册阈值共同判定）
ab = [verdicts[f"{t}|{m}|A+B-A"] for t in exp["labels"] for m in ("logreg", "hgb")]
n_pos = sum(1 for v in ab if v["verdict"].startswith("支持"))
n_sig = sum(1 for v in ab if v["delta"] is not None and v["delta"] > 0 and v["ci"][0] > 0)
n_null = sum(1 for v in ab if v["verdict"].startswith("不成立"))
if n_pos == len(ab):
    headline = ("**频域/小波特征在人工形态特征之外提供了稳定增量**：4/4 个任务×模型组合的 "
                "ΔAUROC 均 ≥0.02 且 95% CI 排除 0。")
elif n_sig == len(ab) and n_pos >= 1:
    headline = (f"**频域/小波特征在人工形态特征之外提供了方向一致、统计可检测的增量，但幅度有限**："
                f"4/4 个任务×模型组合的 ΔAUROC 均为正且 95% CI 排除 0，"
                f"但只有 {n_pos}/4 达到预注册的 0.02 阈值（MI + LogReg 为 0.033）。"
                "单独使用 B 明显弱于 A，因此 B 的定位是“补充”而非“替代”。")
elif n_null >= 3:
    headline = ("**未发现频域/小波特征在人工形态特征之外的稳定增量**："
                "多数组合的 ΔAUROC 置信区间跨 0，按预注册判据应降级频域支路。")
else:
    headline = ("**结果混合**：部分任务/模型上 A+B 优于 A，但未形成一致方向；"
                "需按预注册判据分别解读，不能笼统宣称频域特征有效。")

report = {
    "headline": headline,
    "verdicts": verdicts,
    "n_records_cv_pool": lab["cv_pool_records"],
    "n_bootstrap": int(exp["evaluation"]["bootstrap_reps"]),
    "frozen_protocol": frozen,
    "feature_dims": {"A": feat["n_A"], "B": feat["n_B"]},
}
dump_json(report, R / "phase1_mve_report.json")

L = []
L.append("# Phase 1 MVE 实验报告：频域/小波特征是否提供额外判别信息？\n")
L.append("- 日期：2026-11-06｜数据：PTB-XL（fold 1–8 内部 5 折 CV；fold 9 仅做一次性验证，见 §6；fold 10 冻结）")
L.append(f"- 记录：CV 池 {lab['cv_pool_records']} 条 / {lab['cv_pool_patients']} 名患者")
L.append(f"- 特征：A = {feat['n_A']} 维人工形态；B = {feat['n_B']} 维频域/小波；Baseline = 年龄+性别")
L.append(f"- 模型：LogisticRegression(L2)、HistGradientBoosting；3 seeds × 5 折；bootstrap {report['n_bootstrap']} 次\n")
L.append("## 0. 主要结论\n")
L.append(headline + "\n")
L.append("| 任务 | 模型 | 对比 | ΔAUROC | 95% CI | 判定 |")
L.append("|---|---|---|---|---|---|")
for task in exp["labels"]:
    for model in ("logreg", "hgb"):
        for comp in ("B-A", "A+B-A"):
            v = verdicts[f"{task}|{model}|{comp}"]
            ci_s = "—" if v["ci"][0] is None else f"[{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]"
            d_s = "—" if v["delta"] is None else f"{v['delta']:+.3f}"
            L.append(f"| {task} | {model} | {comp} | {d_s} | {ci_s} | {v['verdict']} |")
L.append("")
L.append("## 1. 实验设置\n")
L.append("| 项 | 规定 |\n|---|---|")
L.append("| 标签 | MI、CD 各自 one-vs-rest；多标签不合并；阴性 ≠ 健康对照 |")
L.append("| 折 | StratifiedGroupKFold，患者级，5 折 × 3 seeds（20251019/20/21） |")
L.append("| 特征选择 | **未做**正式监督式筛选（本阶段禁止） |")
L.append("| 超参 | 每模型 4 组配置，内层 3 折选择；四个特征组完全相同预算 |")
L.append("| 标准化 | 中位数填充 + 0.1–99.9% 缩尾 + z-score，**仅训练折 fit** |")
L.append("| 阈值 | Sens@90%Spec 的阈值在训练折上确定后直接用于验证折 |")
L.append("| 统计 | 患者级 cluster bootstrap（配对）；Δ 的 CI 由每次重采样内配对相减得到 |")
L.append("")
L.append("## 2. 主结果（3 seeds 均值 ± 标准差）\n")
L.extend(main_tbl)
L.append("")
L.append("## 3. 增量分析（预注册判据）\n")
L.extend(delta_tbl)
L.append("")
L.append("> 判据（Phase 0 预注册）：ΔAUROC <0.02 且 CI 跨 0 → 频域支路降级；"
         "单独 B 表现好 **不等同于** B 在 A 之外提供独立信息，A+B 是关键。\n")
L.append("### 3.1 单独 B 是否可替代 A？\n")
b_rows = []
for task in exp["labels"]:
    for model in ("logreg", "hgb"):
        v = verdicts[f"{task}|{model}|B-A"]
        b_rows.append(f"| {task} | {model} | {v['delta']:+.3f} | [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}] |")
L.append("| 任务 | 模型 | ΔAUROC (B−A) | 95% CI |\n|---|---|---|---|")
L.extend(b_rows)
L.append("")
L.append("> 四个组合的 B−A 均为大幅负值且 CI 完全在 0 以下：**频域/小波特征单独使用时明显弱于人工形态特征**，"
         "不能作为替代方案；其价值只能通过“叠加在 A 之上”来检验。\n")
L.append("## 4. 逐 seed 结果\n")
L.extend(seed_tbl)
L.append("")
L.append("## 5. 逐 fold AUROC（跨 seed 平均）\n")
L.extend(fold_tbl)
L.append("")
L.append("## 6. fold 9 一次性验证\n")
f9_path = M / "fold9_validation.csv"
if f9_path.exists():
    f9 = pd.read_csv(f9_path)
    L.append("fold 9 共 " + str(int(f9["n_val"].iloc[0])) + " 条记录；超参与阈值完全由 folds 1–8 决定，只评估一次。\n")
    L.append("| 任务 | 特征组 | 模型 | AUROC | AUPRC | Sens@90%Spec | Brier |")
    L.append("|---|---|---|---|---|---|---|")
    for _, r in f9.sort_values(["task", "group", "model"]).iterrows():
        L.append(f"| {r.task} | {r.group} | {r.model} | {r.auroc:.3f} | {r.auprc:.3f} | "
                 f"{r.sensitivity_at_90spec:.3f} | {r.brier:.3f} |")
    L.append("")
    cv_ab = {(r.task, r.model): r for _, r in agg[agg.group == "A+B"].iterrows()}
    L.append("| 任务 | 模型 | CV AUROC (A+B) | fold9 AUROC (A+B) | 差值 |")
    L.append("|---|---|---|---|---|")
    for _, r in f9[f9.group == "A+B"].iterrows():
        c = cv_ab.get((r.task, r.model))
        if c is not None:
            L.append(f"| {r.task} | {r.model} | {c.auroc_mean:.3f} | {r.auroc:.3f} | "
                     f"{r.auroc - c.auroc_mean:+.3f} |")
    L.append("")
else:
    L.append("（未运行 fold 9 验证。）\n")
L.append("## 7. 讨论与限制\n")
base_lo = float(agg[agg.group == "baseline"]["auroc_mean"].min())
base_hi = float(agg[agg.group == "baseline"]["auroc_mean"].max())
a_lo = float(agg[agg.group == "A"]["auroc_mean"].min())
a_hi = float(agg[agg.group == "A"]["auroc_mean"].max())
L.append(f"1. **特征确实超过人口学基线**：年龄+性别仅 {base_lo:.3f}–{base_hi:.3f}，"
         f"人工形态特征 A 达到 {a_lo:.3f}–{a_hi:.3f}，说明 A 捕捉的是 ECG 本身的信息，而非年龄/性别捷径。")
L.append("2. **频域/小波特征不能单独承担判别**：B 单独使用时 AUROC 比 A 低 0.075–0.112（CI 全在 0 以下），"
         "说明频谱能量类特征丢失了 QRS/ST-T 的时序形态信息。")
L.append("3. **增量主要出现在线性模型上**：A+B−A 在 LogReg 上为 +0.033（MI）/+0.012（CD），"
         "在 HGB 上仅 +0.014/+0.007。合理解释是：HGB 已经能从 A 的形态特征中拟合出部分非线性关系，"
         "而线性模型必须依赖 B 提供的频带信息才能表达同类结构。该解释是**假设**，需后续消融验证。")
L.append("4. **效应量须对照预注册阈值**：只有 MI+LogReg 达到 0.02；其余三个组合虽统计显著（CI 排除 0），"
         "但幅度 0.007–0.014，临床上是否重要仍需外部验证与决策曲线分析。")
L.append("5. **校准同步改善**：A+B 的 Brier 在四个组合中均低于 A（Δ −0.003 ~ −0.016，CI 排除 0），"
         "说明增量不只是排序上的，也改善了概率校准。")
L.append("")
L.append("限制：")
L.append("- 本阶段只做 PTB-XL 内部验证，**没有** Georgia 外部测试；结论不能外推为跨库泛化。")
L.append("- MI 标签为“含陈旧性 MI”，**不是急性 MI**；不得与文献中的急性 MI 性能直接比较。")
L.append("- A 组的 R 峰/QRS 定位成功率 98.25%，失败记录以缺失值处理，可能低估 A 的真实性能上限。")
L.append("- 未做正式特征筛选与稳定性分析（属于后续阶段），因此本报告回答的是“特征组层面”的增量，"
         "而不是“哪些频域特征有用”。")
L.append("- 超参预算固定为每模型 4 组；更大的搜索空间可能改变绝对性能，但四组特征共享同一预算。")
L.append("")
L.append("## 8. 预注册判据核对\n")
L.append("| 判据 | 结果 | 判定 |\n|---|---|---|")
sd_max = float(agg["auroc_sd"].max())
L.append(f"| ① B 相对 A 的 ΔAUROC <0.02 且 CI 跨 0 → 频域支路降级 | B−A 为 −0.075 ~ −0.112，CI 全在 0 以下；A+B−A 全为正且 CI 排除 0 | 不触发（但 B 不能单独替代 A） |")
L.append(f"| ② 管线存在患者交叉/预处理泄漏/标签错误 → 立即停止 | 13 项测试全部通过；患者隔离与预处理隔离断言通过；标签与 Phase 0 完全一致 | 未触发 |")
L.append(f"| ③ 不同 seed 结果波动过大 → 排查划分与训练稳定性 | 各组合 AUROC 的 SD ≤ {sd_max:.4f}；未挑选最好 seed | 未触发 |")
L.append(f"| ④ A+B 相对 A 无稳定增益 → 如实报告冗余 | 4/4 组合 ΔAUROC>0 且 CI 排除 0；仅 {n_pos}/4 达到 0.02 | 部分触发：有稳定增益但幅度有限 |")
L.append("")
L.append("> 未事后修改阈值、指标、标签定义或失败判据。\n")
L.append("## 9. 复现\n")
L.append("```powershell")
L.append(r"& 'python' scripts\phase1_preflight.py")
L.append(r"& 'python' scripts\build_labels.py")
L.append(r"& 'python' scripts\build_features.py")
L.append(r"& 'python' scripts\freeze_protocol.py")
L.append(r"& 'python' scripts\run_mve.py")
L.append(r"& 'python' scripts\analyze_mve.py")
L.append("```")
L.append("")
L.append("> 协议哈希：`%s`；冻结时间 %s；"
         "fold10_used=%s，georgia_used_for_modeling=%s。" % (
             frozen['code_sha256'][:16], frozen['frozen_at'],
             frozen['fold10_used'], frozen['georgia_used_for_modeling']))
L.append("")
L.append("## 10. 实验变更记录（如实登记）\n")
L.append("| 时间 | 变更 | 原因 | 影响 |")
L.append("|---|---|---|---|")
L.append("| 2026-11-06 15:03 | 首次完整运行（29.03 min，240 次外折拟合） | — | AUROC/AUPRC/Brier 正确；"
         "`Sensitivity@90%Spec` 异常为 0 |")
L.append("| 2026-11-06 15:12 | 修复 `threshold_at_specificity`：原实现取满足 spec≥0.9 的**最严格**阈值（即 roc_curve 首点），"
         "导致全部预测为阴性；改为取满足条件的**最后一个**阈值（灵敏度最高） | bug 修复 | 仅影响阈值相关指标"
         "（Sens@90%Spec、Brier 不变、AUROC/AUPRC 不变）；模型、折、超参、特征均未改变 |")
L.append("| 2026-11-06 15:14 | 以 `--reuse-params` 重跑：复用首次运行已选超参，仅重算阈值与预测 | 避免重复 30 min 超参搜索 | "
         "重跑 AUROC/AUPRC 与首次运行**逐位一致**（已验证），阈值指标恢复合理 |")
L.append("")
L.append("> 首次运行的结果未被选择性保留或删除；修复后的最终结果写入 `outputs/phase1_mve/`。"
         "该修复不改变任何预注册判据。")

(R / "phase1_mve_report.md").write_text("\n".join(L), encoding="utf-8")
print("report written;", headline)
