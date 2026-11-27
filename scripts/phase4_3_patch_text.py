# -*- coding: utf-8 -*-
"""Phase 4.3：manuscript_en.md 与 main.tex 的逐条文字修正（断言唯一命中）。"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EN = ROOT / "paper/phase4/manuscript_en.md"
TEX = ROOT / "paper/phase4/main.tex"


def patch(path: Path, pairs: list[tuple[str, str]]) -> None:
    s = path.read_text(encoding="utf-8")
    for old, new in pairs:
        n = s.count(old)
        assert n == 1, f"{path.name}: expected 1 match, got {n} for: {old[:80]}"
        s = s.replace(old, new)
    path.write_text(s, encoding="utf-8")
    print(f"patched {path.name}: {len(pairs)} replacements")


EN_PAIRS = [
    # B6 结论：measurable -> practically meaningful，并给出 TCN 上界
    ("neither family added measurable information beyond the deep representation. The negative residual result is stable across internal cross-validation and an independent test set and should be reported as a finding rather than circumvented by additional fusion layers.",
     "neither family added practically meaningful information beyond the deep representation (the largest residual effect was +0.0008 AUROC, 95% CI +0.0001 to +0.0015). The negative residual result is stable across internal cross-validation and an independent test set and should be reported as a finding."),
    # E 引言 [14-16]
    ("One-dimensional convolutional networks and temporal convolutional networks now match or exceed feature-engineering pipelines on several ECG benchmarks [14–16].",
     "Convolutional and temporal convolutional architectures supply the main building blocks of these models: residual networks [14] and temporal convolutional networks [15] were originally proposed for image recognition and generic sequence modelling, respectively, and deep networks have since reached cardiologist-level performance for arrhythmia detection in ambulatory single-lead ECG [16]. Evidence that they also outperform feature-engineering pipelines for multilead MI and CD recognition under matched conditions is, however, sparser [19]."),
    # 贡献 4
    ("handcrafted and spectral features do not add measurable information beyond the deep representation",
     "handcrafted and spectral features do not add practically meaningful information beyond the deep representation"),
    # C/B8 术语
    ("They are therefore morphologically abnormal while carrying no diagnostic code",
     "They are therefore rhythm-abnormal while carrying no diagnostic code"),
    # §3.4 pre-registered -> 冻结协议 + TCN CI 上界
    ("The pre-registered comparison C+A+B vs C-only gave ΔAUROC = +0.0000 (95% CI −0.0006 to +0.0006) for MI and +0.0004 for CD; the TCN replication gave +0.0008 (CI +0.0001 to +0.0015). The pre-registered gate (Δ ≥ 0.01 with a CI excluding zero) was **not met**.",
     "The comparison pre-specified in the frozen protocol, C+A+B vs C-only, gave ΔAUROC = +0.0000 (95% CI −0.0006 to +0.0006) for MI and +0.0004 (95% CI −0.0004 to +0.0012) for CD; the TCN replication gave +0.0008 (95% CI +0.0001 to +0.0015), whose upper bound lies an order of magnitude below the 0.01 gate. The gate (Δ ≥ 0.01 with a CI excluding zero) was **not met**."),
    # C 补充 CD 的 40 条 AUROC
    ("ResNet1D and TCN differed by +0.002 (95% CI −0.001 to +0.006), preserving the cross-validation ordering without a conclusive separation.",
     "ResNet1D and TCN differed by +0.002 (95% CI −0.001 to +0.006), preserving the cross-validation ordering without a conclusive separation. For CD the same 40 records are scored even higher: the AUROC between CD positives and these records is 0.36 (A+B), 0.57 (ResNet C-only and C+A+B) and 0.64 (TCN), i.e. at or below chance, and 70–75% of them exceed the 90%-specificity threshold. Paced rhythms produce wide QRS complexes that resemble conduction abnormality while carrying no CD diagnostic code, so their CD-negative label is a definitional boundary rather than a clean negative."),
    # B5/B3 §3.6 重写
    ("All models scored lower on fold 10 than under cross-validation (Table 8, Figure 7), but the ordering was preserved: deep models dropped by 0.006–0.013 AUROC, whereas handcrafted models dropped by 0.017–0.042. The largest degradation was for spectral features (B, −0.042). No conclusion changed direction. Because the cross-validation pool excludes records without a diagnostic code while the final test includes 40 of them, part of this drop reflects the population difference: on the 2,158 analysable test records the drop is 0.005–0.007 smaller for every model (Table 8), and the C-original TCN is marginally above its cross-validation value.",
     "For MI, all models scored lower on fold 10 than under cross-validation (Table 8, Figure 7), but the ordering of families was preserved: deep models dropped by 0.006–0.013 AUROC and handcrafted models by 0.017–0.042, the largest degradation being for spectral features (B, −0.042). Two caveats apply. First, cross-validation values are means of per-seed AUROC, whereas fold-10 values are computed from seed-averaged predictions; under a common per-seed aggregation the deep-model drops are 0.008–0.015 (audit in the project report). Second, the cross-validation pool excludes records without a diagnostic code while the final test includes 40 of them, so part of the drop is a population difference: on the 2,158 analysable test records the drop is 0.004–0.008 smaller for every model. For CD, the A vs A+B point estimate changes sign on fold 10 (A 0.860 vs A+B 0.856; Δ = −0.0041, 95% CI −0.0121 to 0.0039, p = 0.284; 2,158 records: Δ = −0.0035, p = 0.362), so neither a gain nor a reversal is established."),
    # B7 定义人口学基线
    ("A reached 0.876/0.890 (MI/CD) and remained well above the demographic baseline (0.678/0.653), confirming that morphological measurements capture genuine cardiac information.",
     "A reached 0.876/0.890 (MI/CD) and remained well above an age-and-sex-only baseline (AUROC 0.678/0.653 for MI/CD), confirming that morphological measurements capture genuine cardiac information."),
    # B3 讨论中 CD 表述
    ("On the independent test, the CD result reversed (A 0.860 vs A+B 0.856), so the small internal gain did not generalize.",
     "On the independent test the CD point estimate changed sign (A 0.860 vs A+B 0.856; Δ = −0.0041, 95% CI −0.0121 to 0.0039, p = 0.284), but the interval includes zero; this is not evidence of a reversal and does not establish a stable gain either."),
    # B6 残余信息 <0.001 -> 至多 0.0008，CI 上界 0.0015
    ("adding 34 morphological and 24 spectral features to a frozen deep representation changed AUROC by less than 0.001, with confidence intervals that exclude any effect of the pre-registered size (0.01)",
     "adding 34 morphological and 24 spectral features to a frozen deep representation changed AUROC by at most 0.0008, with 95% confidence intervals whose upper bound (0.0015) excludes any effect of the pre-specified size (0.01)"),
    # B8 删除 reviewed for this project；补 PTB-XL 基准与融合文献
    ("**Relation to prior work.** The 13 studies reviewed for this project [1–13] mostly compare variants within one feature family (dynamics-based descriptors, recurrence features, shapelets, ensemble trees) or compare a feature pipeline against deep learning on a single dataset, often without a matched control. Several report that handcrafted features are interpretable but less accurate than deep models, and some attempt feature-level fusion.",
     "**Relation to prior work.** The 13 studies that motivated this comparison [1–13] mostly evaluate variants within one feature family (dynamics-based descriptors, recurrence features, shapelets, ensemble trees) or fuse handcrafted descriptors with learned representations inside a single architecture [2,3]; they rarely isolate the residual contribution of the handcrafted block. Benchmarks on PTB-XL report strong deep-model performance [19] but do not quantify what handcrafted or spectral descriptors add on top of a frozen deep representation."),
    # 结论
    ("Under a single, pre-registered protocol on PTB-XL",
     "Under a single protocol pre-specified in a frozen document, on PTB-XL"),
    ("neither handcrafted nor spectral features added measurable information beyond the deep representation",
     "neither handcrafted nor spectral features added practically meaningful information beyond the deep representation"),
]

TEХ_PAIRS = [
    (r"\textbf{Conclusions.} Deep representations clearly outperformed handcrafted and spectral features for these two tasks, while spectral features added little beyond morphology and neither family added measurable information beyond the deep representation. The negative residual result is stable across internal cross-validation and an independent test set and should be reported as a finding rather than circumvented by additional fusion layers.",
     r"\textbf{Conclusions.} Deep representations clearly outperformed handcrafted and spectral features for these two tasks, while spectral features added little beyond morphology and neither family added practically meaningful information beyond the deep representation (the largest residual effect was $+0.0008$ AUROC, 95\% CI $+0.0001$ to $+0.0015$). The negative residual result is stable across internal cross-validation and an independent test set and should be reported as a finding."),
    (r"\item \textbf{A stable negative result}: handcrafted and spectral features do not add measurable information beyond the deep representation, and we report this rather than adding further fusion layers.",
     r"\item \textbf{A stable negative result}: handcrafted and spectral features do not add practically meaningful information beyond the deep representation, and we report this rather than adding further fusion layers."),
    (r"One-dimensional convolutional networks and temporal convolutional networks now match or exceed feature-engineering pipelines on several ECG benchmarks \citep{he2016resnet,bai2018tcn,hannun2019cardiologist}.",
     r"Convolutional and temporal convolutional architectures supply the main building blocks of these models: residual networks \citep{he2016resnet} and temporal convolutional networks \citep{bai2018tcn} were originally proposed for image recognition and generic sequence modelling, respectively, and deep networks have since reached cardiologist-level performance for arrhythmia detection in ambulatory single-lead ECG \citep{hannun2019cardiologist}. Evidence that they also outperform feature-engineering pipelines for multilead MI and CD recognition under matched conditions is, however, sparser \citep{strodthoff2021benchmarks}."),
    (r"MI and CD are the two largest abnormal superclasses after NORM, with sufficient positive counts in the test fold (550 and 496 records, respectively).",
     r"MI and CD, the two tasks studied here, are the largest non-STTC abnormal superclasses (5{,}469 and 4{,}898 records); STTC is larger than CD (5{,}235 records) but was not modelled. Both tasks have sufficient positive counts in the test fold (550 and 496 records, respectively)."),
    (r"They are therefore morphologically abnormal while carrying no diagnostic code",
     r"They are therefore rhythm-abnormal while carrying no diagnostic code"),
    (r"The pre-registered comparison C+A+B vs C-only gave $\Delta$AUROC $=+0.0000$ (95\% CI $-0.0006$ to $+0.0006$) for MI and $+0.0004$ for CD; the TCN replication gave $+0.0008$ (CI $+0.0001$ to $+0.0015$). The pre-registered gate ($\Delta\ge0.01$ with a CI excluding zero) was \textbf{not met}.",
     r"The comparison pre-specified in the frozen protocol, C+A+B vs C-only, gave $\Delta$AUROC $=+0.0000$ (95\% CI $-0.0006$ to $+0.0006$) for MI and $+0.0004$ (95\% CI $-0.0004$ to $+0.0012$) for CD; the TCN replication gave $+0.0008$ (95\% CI $+0.0001$ to $+0.0015$), whose upper bound lies an order of magnitude below the 0.01 gate. The gate ($\Delta\ge0.01$ with a CI excluding zero) was \textbf{not met}."),
    (r"ResNet1D and TCN differed by $+0.002$ (95\% CI $-0.001$ to $+0.006$), preserving the cross-validation ordering without a conclusive separation.",
     r"ResNet1D and TCN differed by $+0.002$ (95\% CI $-0.001$ to $+0.006$), preserving the cross-validation ordering without a conclusive separation. For CD the same 40 records are scored even higher: the AUROC between CD positives and these records is 0.36 (A+B), 0.57 (ResNet C-only and C+A+B) and 0.64 (TCN), i.e. at or below chance, and 70--75\% of them exceed the 90\%-specificity threshold. Paced rhythms produce wide QRS complexes that resemble conduction abnormality while carrying no CD diagnostic code, so their CD-negative label is a definitional boundary rather than a clean negative."),
    (r"All models scored lower on fold 10 than under cross-validation (Table~\ref{tab:cvt}, Figure~\ref{fig:seed}), but the ordering was preserved: deep models dropped by 0.006--0.013 AUROC, whereas handcrafted models dropped by 0.017--0.042. The largest degradation was for spectral features (B, $-0.042$). No conclusion changed direction. Because the cross-validation pool excludes records without a diagnostic code while the final test includes 40 of them, part of this drop reflects the population difference: on the 2{,}158 analysable test records the drop is 0.005--0.007 smaller for every model (Table~\ref{tab:cvt}), and the C-original TCN is marginally above its cross-validation value.",
     r"For MI, all models scored lower on fold 10 than under cross-validation (Table~\ref{tab:cvt}, Figure~\ref{fig:seed}), but the ordering of families was preserved: deep models dropped by 0.006--0.013 AUROC and handcrafted models by 0.017--0.042, the largest degradation being for spectral features (B, $-0.042$). Two caveats apply. First, cross-validation values are means of per-seed AUROC, whereas fold-10 values are computed from seed-averaged predictions; under a common per-seed aggregation the deep-model drops are 0.008--0.015 (audit in the project report). Second, the cross-validation pool excludes records without a diagnostic code while the final test includes 40 of them, so part of the drop is a population difference: on the 2{,}158 analysable test records the drop is 0.004--0.008 smaller for every model. For CD, the A vs A+B point estimate changes sign on fold 10 (A 0.860 vs A+B 0.856; $\Delta=-0.0041$, 95\% CI $-0.0121$ to $0.0039$, $p=0.284$; 2{,}158 records: $\Delta=-0.0035$, $p=0.362$), so neither a gain nor a reversal is established."),
    (r"A reached 0.876/0.890 (MI/CD) and remained well above the demographic baseline (0.678/0.653), confirming that morphological measurements capture genuine cardiac information.",
     r"A reached 0.876/0.890 (MI/CD) and remained well above an age-and-sex-only baseline (AUROC 0.678/0.653 for MI/CD), confirming that morphological measurements capture genuine cardiac information."),
    (r"On the independent test, the CD result reversed (A 0.860 vs A+B 0.856), so the small internal gain did not generalize.",
     r"On the independent test the CD point estimate changed sign (A 0.860 vs A+B 0.856; $\Delta=-0.0041$, 95\% CI $-0.0121$ to $0.0039$, $p=0.284$), but the interval includes zero; this is not evidence of a reversal and does not establish a stable gain either."),
    (r"changed AUROC by less than 0.001, with confidence intervals that exclude any effect of the pre-registered size (0.01)",
     r"changed AUROC by at most 0.0008, with 95\% confidence intervals whose upper bound (0.0015) excludes any effect of the pre-specified size (0.01)"),
    (r"\textbf{Relation to prior work.} The studies reviewed for this project \citep{sun2022dynamic,sun2025multilead,agstdf2026,liang2024ensemble,qu2024shapelets,wang2023cdg,concurrent2024,radiation2024,earlymi2022,multiphase2024,jrqa2024,liu2022acs,sun2020cdg} mostly compare variants within one feature family (dynamics-based descriptors, recurrence features, shapelets, ensemble trees) or compare a feature pipeline against deep learning on a single dataset, often without a matched control. Several report that handcrafted features are interpretable but less accurate than deep models, and some attempt feature-level fusion.",
     r"\textbf{Relation to prior work.} The 13 studies that motivated this comparison \citep{sun2022dynamic,sun2025multilead,agstdf2026,liang2024ensemble,qu2024shapelets,wang2023cdg,concurrent2024,radiation2024,earlymi2022,multiphase2024,jrqa2024,liu2022acs,sun2020cdg} mostly evaluate variants within one feature family (dynamics-based descriptors, recurrence features, shapelets, ensemble trees) or fuse handcrafted descriptors with learned representations inside a single architecture \citep{sun2025multilead,agstdf2026}; they rarely isolate the residual contribution of the handcrafted block. Benchmarks on PTB-XL report strong deep-model performance \citep{strodthoff2021benchmarks} but do not quantify what handcrafted or spectral descriptors add on top of a frozen deep representation."),
    (r"Under a single, pre-registered protocol on PTB-XL",
     r"Under a single protocol pre-specified in a frozen document, on PTB-XL"),
    (r"neither handcrafted nor spectral features added measurable information beyond the deep representation",
     r"neither handcrafted nor spectral features added practically meaningful information beyond the deep representation"),
    (r"\caption{Paired residual gain against the pre-registered 0.01 threshold.}",
     r"\caption{Paired residual gain against the pre-specified 0.01 threshold.}"),
    (r"Table~\ref{tab:sensitivity} reports the pre-specified comparisons under both test-set scopes. AUROC point estimates, directions and significance are unchanged; only the AUPRC of the residual comparison (C+A+B $-$ C-only) reverses sign, with deltas below 0.0015 and confidence intervals crossing zero in both scopes.",
     r"Table~\ref{tab:sensitivity} reports, post hoc, the same comparisons under both test-set scopes. The direction and significance of the AUROC differences are unchanged; only the AUPRC of the residual comparison (C+A+B $-$ C-only) reverses sign, with deltas below 0.0015 and confidence intervals crossing zero in both scopes."),
]

patch(EN, EN_PAIRS)
patch(TEX, TEХ_PAIRS)
