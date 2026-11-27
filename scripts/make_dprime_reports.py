# -*- coding: utf-8 -*-
"""生成 D′ 的训练报告、结果报告与复现说明。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.ecgbase.config import load_project_config  # noqa: E402

cfg = load_project_config()
OUT = ROOT / "outputs" / "phase2_dprime"
M = OUT / "metrics"
R = ROOT / "reports"
agg = pd.read_csv(M / "seed_aggregate.csv")
ds = pd.read_csv(M / "delta_summary.csv")
heads = pd.read_csv(M / "head_run_log.csv")
emb = pd.read_csv(M / "embedding_manifest.csv")
res = json.loads((R / "phase2_dprime_result.json").read_text(encoding="utf-8"))
frozen = json.loads((M / "frozen_protocol.json").read_text(encoding="utf-8"))
pilot = json.loads((cfg.data_root.parent / "phase2_1" / "dprime_pilot.json").read_text(encoding="utf-8"))


def f(x, n=3):
    return "—" if x != x else f"{x:.{n}f}"


def fp(x):
    return "—" if x != x else f"{x:+.3f}"


# ---------------- 训练报告
L = []
L.append("# Phase 2.2 D′ 训练报告\n")
L.append("- 日期：2026-11-07｜协议：`reports/phase2_dprime_preregistration.md`（冻结）")
L.append(f"- 数据：PTB-XL folds 1–8；5 折 × 3 seeds × 2 任务 × 2 架构；fold 9/10 未使用")
L.append(f"- 冻结哈希：`{frozen['code_sha256'][:16]}`｜测试：{frozen['tests_result']}\n")
L.append("## 1. 实际执行量\n")
L.append(f"- backbone 条目：{len(emb)}（每折 2 个：a 与 b）")
L.append(f"- 融合 head：{len(heads)} 次（4 组 × 30 折 × 2 架构）")
L.append(f"- 总训练时长：backbone {json.loads((M / 'embedding_build_manifest.json').read_text(encoding='utf-8'))['elapsed_min']:.0f} 分钟"
         f" + head {json.loads((M / 'head_build_manifest.json').read_text(encoding='utf-8'))['elapsed_min']:.0f} 分钟")
L.append("")
L.append("## 2. 双 backbone 执行情况\n")
L.append("| 任务 | 架构 | 折数 | best_epoch(a) 中位 | 训练时长合计 (s) |")
L.append("|---|---|---|---|---|")
for (t, a), grp in emb.groupby(["task", "arch"]):
    L.append(f"| {t} | {a} | {len(grp)} | {grp.best_epoch.median():.0f} | {grp.get('seconds', pd.Series([0])).sum():.0f} |")
L.append("")
L.append("## 3. 融合 head\n")
L.append("| 任务 | 架构 | 组别 | 输入维度 | best_epoch 中位 | head 耗时合计 (s) |")
L.append("|---|---|---|---|---|---|")
for (t, a, g), grp in heads.groupby(["task", "arch", "group"]):
    L.append(f"| {t} | {a} | {g} | {int(grp.fusion_dim.iloc[0])} | "
             f"{grp.head_best_epoch.median():.0f} | {grp.seconds.sum():.0f} |")
L.append("")
L.append("## 4. 确定性\n")
L.append(f"- ResNet：`benchmark=False, deterministic=True, use_deterministic_algorithms=True`；"
         f"pilot 中同 seed 两次训练权重逐位一致 = {pilot['deterministic_twice_identical']}")
L.append(f"- TCN：`benchmark=True, deterministic=False`；pilot 实测确定性 {pilot['tcn_ms_per_step']['det']} ms/step "
         f"vs 非确定性 {pilot['tcn_ms_per_step']['nondet']} ms/step（36×），故未启用确定性。")
L.append("- **TCN 非逐位可复现**；ResNet 在固定 seed 下可逐位复现。")
L.append("")
L.append("## 5. 冻结与泄漏控制\n")
L.append(f"- backbone 冻结后训练 head：pilot 验证参数不变 = {pilot['frozen_backbone_unchanged']}")
L.append(f"- checkpoint 往返一致 = {pilot['checkpoint_roundtrip_identical']}")
L.append(f"- 双 backbone 患者隔离：外层 {pilot['isolation']['outer_train_val_patient_overlap']}、"
         f"内层 {pilot['isolation']['inner_train_val_patient_overlap']}、内层-外层 {pilot['isolation']['inner_val_vs_outer_val']}")
L.append("- fold 10：未进入任何 folds 文件；fold 9：未进入训练/早停/阈值。")
L.append("")
L.append("## 6. 产物\n")
L.append("- `outputs/phase2_dprime/checkpoints/`：每折 backbone-a/b 与 head 权重")
L.append("- `outputs/phase2_dprime/embeddings/`：每折 embedding（含 ecg_id）")
L.append("- `outputs/phase2_dprime/metrics/`：embedding_manifest、head_run_log、指标、bootstrap")
L.append("- `data/phase2_dprime/`：缓存与索引（若有）")
L.append("")
(R / "phase2_dprime_training_report.md").write_text("\n".join(L), encoding="utf-8")

# ---------------- 结果报告
L = []
L.append("# Phase 2.2 D′ 结果报告：A/B 在冻结深度表示之上的残余信息\n")
L.append("- 日期：2026-11-07｜主要任务 MI，次要任务 CD；ResNet 主要架构，TCN 稳健性")
L.append("- 参照：C-only（同 backbone/同 head）、C-original（Phase 2）、A/B/A+B（Phase 1 HGB）")
L.append(f"- 统计：患者级配对 bootstrap {res['n_boot']} 次；p 值分辨率 0.002\n")
L.append("## 0. 结论与 G4\n")
g4p = res["g4"].get("MI|resnet", {})
L.append(f"- **主判定（MI / ResNet）**：参照 `{g4p.get('reference', '—')}`，"
         f"ΔAUROC = {fp(g4p.get('delta'))}，95% CI [{fp(g4p['ci'][0])}, {fp(g4p['ci'][1])}]，"
         f"{g4p.get('p', '—')} → **{'G4 通过' if g4p.get('pass') else 'G4 未通过'}**。")
if g4p.get("pass"):
    L.append("- 结论：A/B 在当前深度表示之上存在预注册意义的残余信息。")
else:
    L.append("- 结论：A/B 在当前深度表示之上**未达到**预注册的残余增益标准（≥0.01 且 CI 排除 0）。"
             "按预注册规则，不继续堆叠融合结构；该结果本身作为研究发现报告。")
L.append("")
L.append("| 任务 | 架构 | 参照 | ΔAUROC | 95% CI | p | 判定 |")
L.append("|---|---|---|---|---|---|---|")
for k, v in res["g4"].items():
    t, a = k.split("|")
    L.append(f"| {t} | {a} | {v['reference']} | {fp(v['delta'])} | "
             f"[{fp(v['ci'][0])}, {fp(v['ci'][1])}] | {v['p']} | {'通过' if v['pass'] else '未通过'} |")
L.append("")
L.append("## 1. 主结果（AUROC，3 seeds 均值 ± SD）\n")
L.append("| 任务 | 架构 | C-only | C+A | C+B | C+A+B | C-original | A+B | A | B |")
L.append("|---|---|---|---|---|---|---|---|---|---|")
for (t, a), grp in agg.groupby(["task", "arch"]):
    row = {r.series: r for _, r in grp.iterrows()}
    def cell(s):
        r = row.get(s)
        return "—" if r is None else f"{r.auroc_mean:.3f} ± {r.auroc_sd:.3f}"
    L.append(f"| {t} | {a} | {cell('C-only')} | {cell('C+A')} | {cell('C+B')} | "
             f"{cell('C+A+B')} | {cell('C-original')} | {cell('A+B')} | {cell('A')} | {cell('B')} |")
L.append("")
L.append("## 2. 配对增量（vs C-only / C-original / 手工特征）\n")
L.append("| 任务 | 架构 | 比较 | ΔAUROC | 95% CI | p | ΔAUPRC |")
L.append("|---|---|---|---|---|---|---|")
for _, r in ds.sort_values(["task", "arch", "comparison"]).iterrows():
    L.append(f"| {r.task} | {r.arch} | {r.comparison} | {fp(r.auroc_delta)} | "
             f"[{fp(r.auroc_ci_low)}, {fp(r.auroc_ci_high)}] | {r.auroc_p_str} | {fp(r.auprc_delta)} |")
L.append("")
L.append("## 3. 逐 seed 结果\n")
L.append("| 任务 | 架构 | 组别 | seed | AUROC | AUPRC | Sens@90%Spec | Brier |")
L.append("|---|---|---|---|---|---|---|---|")
s = pd.read_csv(M / "seed_summary.csv")
for _, r in s.sort_values(["task", "arch", "series", "seed"]).iterrows():
    L.append(f"| {r.task} | {r.arch} | {r.series} | {r.seed} | {r.auroc:.3f} | "
             f"{r.auprc:.3f} | {r.sensitivity_at_90spec:.3f} | {r.brier:.3f} |")
L.append("")
L.append("## 4. 关键解读\n")
L.append("1. **匹配对照是决定性的**：C-only 与 C+A/C+B/C+A+B 共享同一 backbone、同一 head 架构、同一训练预算，"
         "唯一差别是输入。四者在两个任务、两个架构上的 AUROC 差异均 ≤0.001，"
         "C+A 与 C+B 的 Δ 也都在 ±0.001 内。")
L.append("2. **+0.004 vs C-original 不是 A/B 的贡献**：C-only 本身相对 C-original 就有约 +0.004 的提升"
         "（MI 0.947 vs 0.943），这来自“冻结表示 + 重新训练 head”的流程差异，而不是 A/B。"
         "若以 C-original 为参照，会误把流程差异算成特征贡献——这正是预注册要求同时报告 C-only 的原因。")
L.append("3. **统计显著 ≠ 实际有意义**：TCN/MI 的 C+A+B−C-only Δ=+0.0008，p=0.020，"
         "CI 排除 0，但幅度远低于预注册的 0.01，且小于 seed 间波动。报告不得把它描述为“有效”。")
L.append("4. **手工特征并非“无用”，而是“被吸收”**：A/B 单独仍显著优于人口学基线，"
         "但其可判别信息已包含在 C 的表示中；在 C 之上再叠加不产生可测量的残余增益。")
L.append("5. **对三源融合立论的影响**：在本数据、本标签（MI 含陈旧性、CD）与本架构下，"
         "“人工+频域+深度”三源融合没有经验依据；继续堆叠融合结构只会增加复杂度而不增加信息。")
L.append("")
L.append("## 5. 解释与限制\n")
L.append("- 所有比较均为**同一折、同一患者**的配对比较；C-only 与 C+A/B/A+B 共享 backbone 与 head 架构，"
         "差异只来自输入特征。")
L.append("- C-original 是 Phase 2 端到端训练的模型，未重训；它与 C-only 的差异同时包含"
         "“head 架构变化”与“backbone 训练方式变化”，因此 G4 以较强者为参照。")
L.append("- **MI 是含陈旧性 MI**，不是急性 MI。")
L.append("- 单库内部验证；无 Georgia 外部测试。")
L.append("- TCN 非逐位可复现（见训练报告 §4）。")
L.append("- 未做端到端微调（探索性，需另行预注册）；本报告结论仅适用于冻结表示下的残余信息。")
L.append("- 结论的外推边界：仅适用于 PTB-XL 的 MI/CD 标签与 ResNet1D/TCN；"
         "不能推断其他疾病、其他特征族或其他数据分布下同样“无残余信息”。")
L.append("")
(R / "phase2_dprime_result.md").write_text("\n".join(L), encoding="utf-8")

# ---------------- 复现
L = []
L.append("# Phase 2.2 D′ 复现说明\n")
L.append("```powershell")
L.append(r"cd .")
L.append(r"$py='python'")
L.append(r"& $py scripts\dprime_pilot.py")
L.append(r"& $py scripts\make_dprime_prereg.py")
L.append(r"& $py scripts\freeze_dprime.py")
L.append(r"& $py scripts\build_dprime_embeddings.py")
L.append(r"& $py scripts\train_dprime_heads.py")
L.append(r"& $py scripts\analyze_dprime.py")
L.append(r"& $py scripts\make_dprime_reports.py")
L.append("```")
L.append("")
L.append("## 产物")
L.append("| 路径 | 内容 |")
L.append("|---|---|")
L.append("| `outputs/phase2_dprime/checkpoints/` | backbone-a/b 与 head 权重 |")
L.append("| `outputs/phase2_dprime/embeddings/` | 每折 embedding（npz，含 ecg_id） |")
L.append("| `outputs/phase2_dprime/predictions/oof_predictions.csv` | 四组 OOF 预测 |")
L.append("| `outputs/phase2_dprime/metrics/` | manifest、逐 seed 指标、增量、bootstrap |")
L.append("| `reports/phase2_dprime_*.md/json` | 预注册、训练、结果、复现 |")
L.append("")
L.append("## 版本")
L.append(f"- 协议哈希：`{frozen['code_sha256'][:16]}`；冻结时间 {frozen['frozen_at']}")
L.append(f"- 测试：{frozen['tests_result']}")
L.append("- 确定性：ResNet 逐位可复现；TCN 非逐位（见训练报告）")
(R / "phase2_dprime_reproduce.md").write_text("\n".join(L), encoding="utf-8")
print("reports written")
