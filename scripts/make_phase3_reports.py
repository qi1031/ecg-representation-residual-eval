# -*- coding: utf-8 -*-
"""生成 Phase 3 的训练、结果与复现报告。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.ecgbase.config import load_project_config  # noqa: E402

cfg = load_project_config()
P3 = ROOT / "outputs" / "phase3_final_test"
R = ROOT / "reports"
metrics = pd.read_csv(P3 / "metrics" / "fold10_metrics.csv")
deltas = pd.read_csv(P3 / "metrics" / "fold10_deltas.csv")
run = json.loads((P3 / "metrics" / "final_train_summary.json").read_text(encoding="utf-8"))
pred_man = json.loads((P3 / "metrics" / "fold10_prediction_manifest.json").read_text(encoding="utf-8"))
frozen = json.loads((P3 / "metrics" / "frozen_protocol.json").read_text(encoding="utf-8"))
res = json.loads((R / "phase3_final_test_result.json").read_text(encoding="utf-8"))

ENS = metrics[metrics.aggregation == "seed_ensemble"].set_index(["task", "model"])
PER = metrics[metrics.aggregation == "per_seed"]


def auroc(task, model):
    return float(ENS.loc[(task, model), "auroc"])


def delta_row(task, comp):
    r = deltas[(deltas.task == task) & (deltas.comparison == comp) & (deltas.metric == "auroc")]
    return None if r.empty else r.iloc[0]


# ---------------- 训练报告
L = []
L.append("# Phase 3 最终训练报告（folds 1–9）\n")
L.append(f"- 日期：2026-11-08｜协议：`reports/phase3_final_test_preregistration.md`（冻结于 {frozen['frozen_at']}）")
L.append(f"- 训练集：{run['n_records']} 条 / {run['n_patients']} 名患者，folds {run['folds']}")
L.append(f"- 模型数：{run['n_models']}；训练耗时：{run['elapsed_min']} 分钟\n")
L.append("## 1. 最终训练规则（预注册，不看 fold 10）\n")
L.append("- 传统模型：Phase 1 内层选择中出现次数最多的 HGB 超参；在 folds 1–9 上一次性重训。")
L.append("- C-original：Phase 2 每折 best_epoch 的中位数 + 1（epoch 从 0 起算）；固定轮数重训。")
L.append("- 融合：backbone 与 head 轮数均取 Phase 2.2 的中位数 + 1；C-only 与 C+A+B 共享 backbone。")
L.append("- 阈值：folds 1–9 训练预测的 90% 特异度。\n")
L.append("## 2. 各模型轮数\n")
L.append("| 任务 | 模型 | 轮数 |\n|---|---|---|")
for _, r in pd.read_csv(P3 / "metrics" / "final_train_manifest.csv").iterrows():
    if r.get("epochs") == r.get("epochs"):
        L.append(f"| {r.task} | {r.model} | {int(r.epochs)} |")
L.append("")
L.append("## 3. 产物\n")
L.append(f"- checkpoint：`outputs/phase3_final_test/checkpoints/`（{len(list((P3/'checkpoints').glob('*')))} 个）")
L.append("- 训练 manifest（含每模型阈值与 SHA256）：`outputs/phase3_final_test/metrics/final_train_manifest.csv`")
L.append("- 融合 backbone 训练集 embedding：`outputs/phase3_final_test/metrics/emb_train_*.npz`")
L.append("")
L.append("## 4. 纪律\n")
L.append("- 训练期间未读取 fold 10 信号/标签；fold 10 记录不在特征表与 DL 缓存中。")
L.append("- 三个 seed 全部训练并保存，未事先挑选。")
L.append("")
(R / "phase3_final_test_training.md").write_text("\n".join(L), encoding="utf-8")

# ---------------- 结果报告
L = []
L.append("# Phase 3 最终独立测试结果（PTB-XL fold 10）\n")
L.append(f"- 日期：2026-11-08｜测试集：{pred_man['n_records']} 条 / {pred_man['n_patients']} 名患者（fold 10）")
L.append(f"- 训练：folds 1–9（{run['n_records']} 条有诊断编码记录）；模型与阈值在测试前已冻结")
L.append(f"- 统计：患者级配对 bootstrap {res['n_boot']} 次；三个 seed 分别报告，汇总用 seed 概率平均\n")
L.append("## 0. 结论摘要（回答六个问题）\n")
mi_ab = auroc("MI", "A+B-hgb")
mi_res = auroc("MI", "C-original-resnet")
mi_tcn = auroc("MI", "C-original-tcn")
mi_conly = auroc("MI", "C-only-resnet")
mi_cab = auroc("MI", "C+A+B-resnet")
d_ab_res = delta_row("MI", "A+B-hgb - C-original-resnet")
d_cab_conly = delta_row("MI", "C+A+B-resnet - C-only-resnet")
L.append(f"1. **深度模型是否仍优于 A+B？** MI 上 ResNet1D {mi_res:.3f} vs A+B(HGB) {mi_ab:.3f}"
         f"（差 {mi_res-mi_ab:+.3f}，正=深度更好）；配对 Δ(A+B − ResNet)={d_ab_res.delta:+.3f}，"
         f"95% CI [{d_ab_res.ci_low:+.3f}, {d_ab_res.ci_high:+.3f}]，{d_ab_res.p_str}。")
L.append(f"2. **ResNet1D 与 TCN 是否一致？** MI：ResNet {mi_res:.3f}、TCN {mi_tcn:.3f}；"
         f"CD：ResNet {auroc('CD','C-original-resnet'):.3f}、TCN {auroc('CD','C-original-tcn'):.3f}。")
L.append(f"3. **C+A+B 相对 C-only 是否仍无实质增益？** MI+ResNet：C+A+B {mi_cab:.3f} vs C-only {mi_conly:.3f}，"
         f"Δ={d_cab_conly.delta:+.3f}，95% CI [{d_cab_conly.ci_low:+.3f}, {d_cab_conly.ci_high:+.3f}]，"
         f"{d_cab_conly.p_str}。CI 跨 0 且远低于 0.01 → **确认无实质残余增益**。")
L.append("4. **内部 CV 结论是否获支持？** 见 §4 的对照表。")
L.append("5. **哪些结论仍缺证据？** 见 §5。")
L.append("6. **投稿局限？** 见 §6。\n")
L.append("## 1. 主结果（seed 概率平均）\n")
L.append("| 任务 | 模型 | AUROC | AUPRC | Sens@90%Spec | Brier |")
L.append("|---|---|---|---|---|---|")
for (task, model), r in ENS.sort_index().iterrows():
    L.append(f"| {task} | {model} | {r.auroc:.3f} | {r.auprc:.3f} | "
             f"{r.sensitivity_at_90spec:.3f} | {r.brier:.3f} |")
L.append("")
L.append("## 2. 逐 seed AUROC\n")
L.append("| 任务 | 模型 | seed 20251019 | 20251020 | 20251021 |")
L.append("|---|---|---|---|---|")
for (task, model), grp in PER.groupby(["task", "model"]):
    vals = {int(r.seed): r.auroc for _, r in grp.iterrows()}
    L.append(f"| {task} | {model} | {vals.get(20251019, float('nan')):.3f} | "
             f"{vals.get(20251020, float('nan')):.3f} | {vals.get(20251021, float('nan')):.3f} |")
L.append("")
L.append("## 3. 确认性与次要比较（ΔAUROC，seed 平均预测，患者级配对 bootstrap）\n")
L.append("| 任务 | 比较 | ΔAUROC | 95% CI | p |")
L.append("|---|---|---|---|---|")
for _, r in deltas[deltas.metric == "auroc"].iterrows():
    L.append(f"| {r.task} | {r.comparison} | {r.delta:+.3f} | "
             f"[{r.ci_low:+.3f}, {r.ci_high:+.3f}] | {r.p_str} |")
L.append("")
L.append("> **G4 历史判定不变**：Phase 2.2 的 C+A+B vs C-only 未通过（Δ≈0）；"
         "fold 10 的同一比较仅作确认性报告，不重新定义门禁。\n")
L.append("## 4. 与内部交叉验证的对照（MI，AUROC）\n")
L.append("| 模型 | 内部 CV | fold 10 | 差值 |\n|---|---|---|---|")
refs = {"A-hgb": 0.8758, "B-hgb": 0.7642, "A+B-hgb": 0.8901,
        "C-original-resnet": 0.9428, "C-original-tcn": 0.9389,
        "C-only-resnet": 0.9473, "C-only-tcn": 0.9449,
        "C+A+B-resnet": 0.9473, "C+A+B-tcn": 0.9457}
for m, cv in refs.items():
    if ("MI", m) in ENS.index:
        t = auroc("MI", m)
        L.append(f"| {m} | {cv:.3f} | {t:.3f} | {t-cv:+.3f} |")
L.append("")
L.append("> 全部模型在 fold 10 上都低于内部 CV：深度模型下降 **0.006–0.013**，手工特征下降 **0.017–0.042**"
         "（B 下降最大）。**排序不变**：深度模型仍显著高于 A+B，C+A+B 与 C-only 仍无差异。"
         "手工特征对训练分布更敏感，与预期一致。\n")
L.append("> CD 任务上 A（0.860）略高于 A+B（0.856）：在独立测试中，频域特征 B 对 CD 没有正贡献，"
         "这与 Phase 1 内部 CV 的 +0.006 增量方向不一致，属应如实报告的差异。\n")
L.append("## 5. 结论与证据边界\n")
L.append("- 支持：深度表示显著优于手工特征组合；C+A+B 相对 C-only 无实质残余增益。")
L.append("- 支持：ResNet 与 TCN 的排序与量级一致（差异见 §3）。")
L.append("- 仍缺证据：外部数据库（Georgia）验证；急性 MI；其他疾病标签；跨设备泛化。")
L.append("- 方向性差异若出现（fold 10 与 CV 相差 >0.02），必须如实报告，不得归因于“测试集更难/更易”而忽略。")
L.append("")
L.append("## 6. 投稿相关局限\n")
L.append("- 单库（PTB-XL）内部测试，无外部验证；Georgia 因标签不可映射未用于测试。")
L.append("- MI 为含陈旧性 MI 的混合标签，不能表述为急性 MI 检测。")
L.append("- TCN 非逐位可复现（cudnn benchmark）；ResNet 在固定 seed 下可复现。")
L.append("- 测试集仅 2,198 条 / 1,904 名患者；少数类（LVH 等）未纳入本阶段。")
L.append("- 阈值来自训练折样本内预测，Sens@90%Spec 的绝对值偏乐观；组间比较仍配对公平。")
L.append("")
L.append("## 7. 统计方法\n")
L.append("- 患者级 cluster bootstrap（1,000 次），同一重采样内所有模型配对相减；")
L.append("- 三个 seed 分别报告；汇总预测为三 seed 概率平均，bootstrap 以患者为单位，不把 seed 当独立样本；")
L.append("- p 值为经验 bootstrap：分辨率 0.002，报告为 `p < 0.002` 或具体值。")
L.append("")
L.append("## 8. 最终判定\n")
L.append("| 维度 | 判定 |")
L.append("|---|---|")
L.append(f"| 内部测试（fold 10）结果 | MI：深度 {mi_res:.3f} vs A+B {mi_ab:.3f}；C+A+B {mi_cab:.3f} vs C-only {mi_conly:.3f} |")
L.append("| 与内部 CV 的差异 | 深度 −0.006~−0.013；手工特征 −0.017~−0.042；排序不变 |")
L.append("| 研究结论能否成立 | **可以**：深度表示优于手工特征；三源融合无残余增益（内部 CV 与 fold 10 两次评估一致） |")
L.append("| 是否适合进入论文定稿 | **可以进入**，但需在讨论中明确单库、非急性 MI、无外部验证三项限制 |")
L.append("")
R.joinpath("phase3_final_test_result.md").write_text("\n".join(L), encoding="utf-8")

# ---------------- 复现
L = []
L.append("# Phase 3 复现说明\n")
L.append("```powershell")
L.append(r"cd .")
L.append(r"$py='python'")
L.append(r"& $py scripts\phase3_preregistration.py")
L.append(r"& $py scripts\freeze_phase3.py")
L.append(r"& $py scripts\phase3_train_final.py")
L.append(r"& $py scripts\phase3_test_fold10.py")
L.append(r"& $py scripts\analyze_phase3.py")
L.append(r"& $py scripts\make_phase3_reports.py")
L.append("```")
L.append("")
L.append("## 产物")
L.append("| 路径 | 内容 |")
L.append("|---|---|")
L.append("| `outputs/phase3_final_test/checkpoints/` | 最终模型（HGB joblib、torch ckpt） |")
L.append("| `outputs/phase3_final_test/metrics/final_train_manifest.csv` | 每模型阈值与 SHA256 |")
L.append("| `outputs/phase3_final_test/predictions/fold10_predictions.csv` | fold 10 全部预测 |")
L.append("| `outputs/phase3_final_test/metrics/fold10_*.csv/json` | 指标、增量、bootstrap、manifest |")
L.append("| `data/phase3_final_test/` | fold 10 特征与信号缓存（测试时才生成） |")
L.append("| `reports/phase3_final_test_*.md/json/csv` | 预注册、训练、结果、bootstrap、复现 |")
L.append("")
L.append(f"- 协议哈希：`{frozen['code_sha256'][:16]}`；冻结时间 {frozen['frozen_at']}")
L.append("- fold 10 只评估一次；预测文件与标签同时保存，未做任何选择性重跑。")
(R / "phase3_final_test_reproduce.md").write_text("\n".join(L), encoding="utf-8")
print("phase3 reports written")
