# -*- coding: utf-8 -*-
"""Phase 4.3 补丁二：EN/ZH/TeX 的 §3.1、§3.5、§2.8、Limitations 与 Table 3 标注。"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EN = ROOT / "paper/phase4/manuscript_en.md"
ZH = ROOT / "paper/phase4/manuscript_zh.md"
TEX = ROOT / "paper/phase4/main.tex"

EN_PAIRS = [
    ("MI and CD are the two largest abnormal superclasses after NORM, with sufficient positive counts in the test fold (550 and 496 records, respectively).",
     "MI and CD, the two tasks studied here, are the largest non-STTC abnormal superclasses (5,469 and 4,898 records); STTC is larger than CD (5,235 records) but was not modelled. Both tasks have sufficient positive counts in the test fold (550 and 496 records, respectively)."),
    ("ResNet1D and TCN differed by +0.002 (95% CI −0.001 to +0.006), preserving the cross-validation ordering without a conclusive separation.",
     "ResNet1D and TCN differed by +0.002 (95% CI −0.001 to +0.006), preserving the cross-validation ordering without a conclusive separation. For CD the same 40 records are scored even higher: the AUROC between CD positives and these records is 0.36 (A+B), 0.57 (ResNet C-only and C+A+B) and 0.64 (TCN), i.e. at or below chance, and 70–75% of them exceed the 90%-specificity threshold. Paced rhythms produce wide QRS complexes that resemble conduction abnormality while carrying no CD diagnostic code, so their CD-negative label is a definitional boundary rather than a clean negative."),
    ("- **Handcrafted/spectral models**: histogram gradient boosting (HGB), with hyperparameters fixed from the development folds (the most frequently selected configuration); no re-tuning for the final training.",
     "- **Handcrafted/spectral models**: histogram gradient boosting (HGB) as the primary classifier, with logistic regression as a secondary classifier; hyperparameters were fixed from the development folds (the most frequently selected configuration), with no re-tuning for the final training."),
    ("8. **No clinical utility claim.** Discrimination on a retrospective public dataset does not establish diagnostic or deployment performance.",
     "8. **No clinical utility claim.** Discrimination on a retrospective public dataset does not establish diagnostic or deployment performance.\n9. **Negative definition differs between development and test.** Records without a diagnostic code were excluded from cross-validation but retained as negatives in the primary test scope, so 40 of the 2,198 test records would not have entered training. The 2,158-record scope matches the training definition; it is reported as a sensitivity analysis, while the 2,198-record scope remains primary."),
]

ZH_PAIRS = [
    ("- **人工/频域模型**：直方图梯度提升（HGB），超参取自开发折中出现次数最多的配置，最终训练不再搜索；",
     "- **人工/频域模型**：以直方图梯度提升（HGB）为主分类器，逻辑回归为辅助分类器；超参取自开发折中出现次数最多的配置，最终训练不再搜索；"),
    ("8. **不作临床效用主张。** 回顾性公开数据上的判别力不等于诊断或部署性能。",
     "8. **不作临床效用主张。** 回顾性公开数据上的判别力不等于诊断或部署性能。\n9. **开发与测试的阴性定义不一致。** 无诊断编码记录在交叉验证中被排除，但在主口径测试中作为阴性保留，因此 2,198 条中有 40 条不会进入训练。2,158 条口径与训练定义一致，作为敏感性分析报告；主口径仍为 2,198 条。"),
]

TEX_PAIRS = [
    (r"\item \textbf{Handcrafted/spectral models}: histogram gradient boosting (HGB), with hyperparameters fixed from the development folds (the most frequently selected configuration); no re-tuning for the final training.",
     r"\item \textbf{Handcrafted/spectral models}: histogram gradient boosting (HGB) as the primary classifier, with logistic regression as a secondary classifier; hyperparameters were fixed from the development folds (the most frequently selected configuration), with no re-tuning for the final training."),
    (r"\item \textbf{No clinical utility claim.} Discrimination on a retrospective public dataset does not establish diagnostic or deployment performance.",
     r"\item \textbf{No clinical utility claim.} Discrimination on a retrospective public dataset does not establish diagnostic or deployment performance." + "\n" +
     r"\item \textbf{Negative definition differs between development and test.} Records without a diagnostic code were excluded from cross-validation but retained as negatives in the primary test scope, so 40 of the 2{,}198 test records would not have entered training. The 2{,}158-record scope matches the training definition; it is reported as a sensitivity analysis, while the 2{,}198-record scope remains primary."),
]

for path, pairs in ((EN, EN_PAIRS), (ZH, ZH_PAIRS), (TEX, TEX_PAIRS)):
    s = path.read_text(encoding="utf-8")
    for old, new in pairs:
        n = s.count(old)
        assert n == 1, f"{path.name}: expected 1, got {n} for {old[:60]}"
        s = s.replace(old, new)
    path.write_text(s, encoding="utf-8")
    print("patched", path.name, len(pairs))
