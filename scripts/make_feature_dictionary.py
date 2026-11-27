# -*- coding: utf-8 -*-
"""生成 reports/phase1_feature_dictionary.md（特征定义 + 实际分布 + 缺失率）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.ecgbase.config import load_project_config  # noqa: E402
from src.features.spec import A_SPEC, B_SPEC, FEATURE_PARAMS  # noqa: E402

cfg = load_project_config()
fa = pd.read_parquet(cfg.data_root / "features_A.parquet")
fb = pd.read_parquet(cfg.data_root / "features_B.parquet")
summary = json.loads((cfg.data_root / "feature_summary.json").read_text(encoding="utf-8"))


def desc(df: pd.DataFrame, name: str):
    s = df[name]
    return (f"{s.isna().mean()*100:.2f}%", f"{s.median():.3f}",
            f"{s.quantile(.25):.3f}", f"{s.quantile(.75):.3f}")


L = []
L.append("# Phase 1 特征字典（冻结版 v1.0）\n")
L.append(f"- 生成时间：2026-11-06｜数据：PTB-XL，250 Hz，10 s（2500 点 × 12 导联）")
L.append(f"- 记录数：{summary['n_records']}（CV 池 fold 1–8 + fold 9；fold 10 未提取）")
L.append(f"- A 组：{summary['n_A']} 维，成功率 {summary['ok_A_rate']*100:.2f}%")
L.append(f"- B 组：{summary['n_B']} 维，成功率 {summary['ok_B_rate']*100:.2f}%")
L.append(f"- 提取耗时：{summary['elapsed_min']} 分钟\n")
L.append("## 0. 计算约定\n")
L.append("| 项 | 规定 |\n|---|---|")
L.append("| 读取 | PTB-XL `records500`，500 Hz，12 导联，mV |")
L.append("| 重采样 | `resample_poly(up=1, down=2, window=kaiser, beta=5.0)` → 250 Hz |")
L.append("| A 组信号 | 0.5–40 Hz 零相位 Butterworth 带通（order=3）后测量 |")
L.append("| B 组信号 | **250 Hz 原始重采样信号**（保留 D1/D2 高频子带；仅 Welch 分段内 detrend） |")
L.append("| 归一化 | 特征表保留物理单位（mV/Hz/ratio）；标准化在训练折内拟合（见 pipeline） |")
L.append("| R 峰 | lead II，5–20 Hz 带通 → 导数平方 → 120 ms 平滑 → 峰值检测（≥0.25 s 间距） |")
L.append("| QRS 起止 | 多导联导数包络 15% 阈值；时限限制 40–200 ms |")
L.append("| T 波终点 | 幅度降至峰值 15%；QT 限制 200–600 ms |")
L.append("| PR | lead II P 波阈值法；限制 60–400 ms，否则缺失 |")
L.append("")

for group, spec, df in (("A", A_SPEC, fa), ("B", B_SPEC, fb)):
    L.append(f"## {group} 组特征（{len(spec)} 维）\n")
    L.append("| # | 特征 | 单位 | 导联 | 定义 | 计算方法 | 缺失率 | 中位数 | IQR |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for i, (name, unit, leads, definition, method) in enumerate(spec, 1):
        miss, med, q1, q3 = desc(df, name)
        L.append(f"| {i} | `{name}` | {unit} | {leads} | {definition} | {method} | {miss} | {med} | {q1}–{q3} |")
    L.append("")

L.append("## 1. 参数（固定）\n")
L.append("```json")
L.append(json.dumps(FEATURE_PARAMS, ensure_ascii=False, indent=2))
L.append("```\n")
L.append("## 2. 与 Phase 0 设计的差异\n")
L.append("- Phase 0 设计文档写的是“A 约 30 个核心特征、B 约 24 个”。实际实现 **A = 34、B = 24**，"
         "A 多出的 4 个是 QRS 面积/峰峰值与 3 个导联特异 ST-T 幅值；没有删减任何 Phase 0 列出的特征类别。")
L.append("- Phase 0 曾设想 A 为 110–140 维（12 导联全展开）；本阶段按任务书要求收敛到约 30 维，"
         "只保留跨导联统计量与少量关键导联，避免维度爆炸与小样本过拟合。该收敛在实验前完成，**未依据任何验证结果调整**。")
L.append("- B 组严格 24 维，与 Phase 0 的 B 方案一致（5 个 Welch 相对频带 + 谱熵 + 主频 + 低/高比 + "
         "6 个 db4 子带 × 2 组 + 小波熵 + 3 个 V1–V3/V5–V6 对比）。\n")
L.append("## 3. 缺失情况\n")
L.append("| 特征 | 缺失率 |\n|---|---|")
for k, v in sorted(summary["a_missing_rate"].items(), key=lambda x: -x[1])[:8]:
    L.append(f"| `{k}` | {v*100:.2f}% |")
L.append("")
L.append("> A 组缺失主要来自 PR 不可测、T 波终点无法定位、R 峰/QRS 定位失败；"
         "缺失值在训练折内用中位数填充，并做 0.1%–99.9% 缩尾与标准化。\n")

(ROOT / "reports" / "phase1_feature_dictionary.md").write_text("\n".join(L), encoding="utf-8")
print("written; A dim", len(A_SPEC), "B dim", len(B_SPEC))
