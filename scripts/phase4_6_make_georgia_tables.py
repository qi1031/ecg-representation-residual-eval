# -*- coding: utf-8 -*-
"""生成 Phase 4.6 Georgia 表。"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "paper/phase4/tables"
R = ROOT / "reports"
S = pd.read_csv(R / "phase4_5B_georgia_metric_summary.csv", encoding="utf-8-sig")
P = pd.read_csv(R / "phase4_5B_georgia_pairwise_comparison.csv", encoding="utf-8-sig")
V = pd.read_csv(R / "phase4_6_seed_variability.csv", encoding="utf-8-sig")
M = pd.read_csv(R / "phase4_5A_georgia_cd_mapping.csv", encoding="utf-8-sig")
SA = S[S.aggregation == "seed_averaged"].set_index("model_name")
MODELS = ["A-HGB", "B-HGB", "A+B-HGB", "C-original-ResNet1D", "C-original-TCN",
          "C-only-ResNet1D", "C-only-TCN", "C+A+B-ResNet1D", "C+A+B-TCN"]
SHORT = {"A-HGB": "A-HGB", "B-HGB": "B-HGB", "A+B-HGB": "A+B-HGB",
         "C-original-ResNet1D": "C-orig-ResNet", "C-original-TCN": "C-orig-TCN",
         "C-only-ResNet1D": "C-only-ResNet", "C-only-TCN": "C-only-TCN",
         "C+A+B-ResNet1D": "C+A+B-ResNet", "C+A+B-TCN": "C+A+B-TCN"}


def f3(x):
    return f"{float(x):.3f}"


def ci(r, k):
    return f"{f3(r[k])} ({f3(r[k + '_ci_low'])}--{f3(r[k + '_ci_high'])})"

rows = [r"\begin{table}[htbp]", r"\centering", r"\scriptsize",
        r"\caption{Georgia CD external validation of the frozen models (seed-averaged predictions; "
        r"7{,}464 records, 2{,}129 CD-positive). Sensitivity is evaluated at the frozen PTB-XL "
        r"threshold; specificity is the actual Georgia specificity at that threshold, not a fixed 90\%. "
        r"Both operating-point metrics include 95\% record-level bootstrap CIs.}",
        r"\label{tab:georgia}", r"\setlength{\tabcolsep}{2pt}",
        r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{lccccc}", r"\toprule",
        r"Model & AUROC (95\% CI) & AUPRC (95\% CI) & Sensitivity (95\% CI) & "
        r"Specificity (95\% CI) & Brier (95\% CI) \\", r"\midrule"]
for m in MODELS:
    r = SA.loc[m]
    rows.append(f"{SHORT[m]} & {ci(r,'auroc')} & {ci(r,'auprc')} & "
                f"{ci(r,'sensitivity_at_frozen_threshold')} & {ci(r,'specificity')} & "
                f"{ci(r,'brier')} \\\\")
rows += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
(T / "t9_georgia_main.tex").write_text("\n".join(rows), encoding="utf-8")

sel = ["C-original-ResNet1D minus A+B-HGB", "C-original-TCN minus A+B-HGB",
       "C-only-ResNet1D minus A+B-HGB", "C-only-TCN minus A+B-HGB",
       "C+A+B-ResNet1D minus C-only-ResNet1D", "C+A+B-TCN minus C-only-TCN",
       "C-original-ResNet1D minus C-original-TCN"]
rows = [r"\begin{table}[htbp]", r"\centering", r"\scriptsize",
        r"\caption{Paired Georgia comparisons. Delta = first-named minus second-named; 95\% CI from "
        r"1{,}000 record-level paired bootstrap resamples. $p_{\mathrm{Holm}}$ corrects within the four "
        r"deep-vs-A+B comparisons and within the two residual comparisons separately. The final "
        r"C-original-ResNet1D vs C-original-TCN comparison is exploratory and unadjusted and is not "
        r"part of either Holm family.}",
        r"\label{tab:georgiapairs}", r"\setlength{\tabcolsep}{3pt}",
        r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{lrrrr}", r"\toprule",
        r"Comparison & $\Delta$AUROC & 95\% CI & $p$ (unadjusted) & $p_{\mathrm{Holm}}$ \\",
        r"\midrule"]
for comp in sel:
    r = P[(P.comparison == comp) & (P.metric == "auroc")].iloc[0]
    p = "<0.002" if float(r.p_value) == 0 else f"{float(r.p_value):.3f}"
    if comp.endswith("C-original-TCN"):
        ph = "exploratory"
    elif float(r.p_value) == 0:
        ph = "<0.002"
    elif comp.startswith("C+A+B"):
        ph = "0.770" if "ResNet" in comp else "0.036"
    else:
        ph = p
    rows.append(f"{comp.replace(' minus ', ' $-$ ')} & +{float(r.delta):.4f} & "
                f"{float(r.ci_low):+.4f} to {float(r.ci_high):+.4f} & {p} & {ph} \\\\")
rows += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
(T / "t10_georgia_comparison.tex").write_text("\n".join(rows), encoding="utf-8")

rows = [r"\begin{table}[htbp]", r"\centering", r"\scriptsize",
        r"\caption{Georgia CD per-seed results and seed-averaging effect. HGB predictions were "
        r"identical across seeds; deep-model probabilities differed and were averaged.}",
        r"\label{tab:georgiaseed}", r"\setlength{\tabcolsep}{2pt}",
        r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{lcccccc}", r"\toprule",
        r"Model & AUROC seed 1/2/3 & Brier seed 1/2/3 & Per-seed mean AUROC & Seed-avg AUROC & "
        r"Seed-avg Brier & Gain \\", r"\midrule"]
for m in MODELS:
    r = V[V.model_name == m].iloc[0]
    a = [float(x) for x in str(r.per_seed_auroc).split(";")]
    b = [float(x) for x in str(r.per_seed_brier).split(";")]
    rows.append(f"{SHORT[m]} & {a[0]:.3f}/{a[1]:.3f}/{a[2]:.3f} & {b[0]:.3f}/{b[1]:.3f}/{b[2]:.3f} & "
                f"{float(r.per_seed_mean_auroc):.3f} & {float(r.seed_averaged_auroc):.3f} & "
                f"{float(r.seed_averaged_brier):.3f} & {float(r.ensemble_gain_auroc):+.4f} \\\\")
rows += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
(T / "t13_georgia_seed.tex").write_text("\n".join(rows), encoding="utf-8")

pos = M[M.classification == "CD-positive"].copy()
pos = pos.sort_values("record_count_dedup", ascending=False)
rows = [r"\begin{table}[htbp]", r"\centering", r"\scriptsize",
        r"\caption{Georgia CD-positive SNOMED-CT mapping used in the external validation. "
        r"Record counts are after de-duplication and are not mutually exclusive across codes.}",
        r"\label{tab:georgiamap}", r"\setlength{\tabcolsep}{3pt}",
        r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{llrr}", r"\toprule",
        r"SNOMED-CT & Description & Records & PTB-XL CD equivalent \\", r"\midrule"]
for _, r in pos.iterrows():
    rows.append(f"{int(r.snomed_code)} & {str(r.description).replace('_',' ')} & "
                f"{int(r.record_count_dedup)} & {str(r.ptbxl_cd_equivalent).replace('_',' ')} \\\\")
rows += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
(T / "t14_georgia_mapping.tex").write_text("\n".join(rows), encoding="utf-8")
print("wrote Georgia tables")
