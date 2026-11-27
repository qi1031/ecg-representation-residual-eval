# -*- coding: utf-8 -*-
"""Phase 4.6.2: Table 9 operating-point CIs from existing bootstrap summary."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "reports"
T = ROOT / "paper/phase4/tables"
S = pd.read_csv(R / "phase4_5B_georgia_metric_summary.csv", encoding="utf-8-sig")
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


rows = []
for m in MODELS:
    r = SA.loc[m]
    rows.append({"model_name": m, "threshold": r.threshold,
                 "sensitivity": r.sensitivity_at_frozen_threshold,
                 "sensitivity_ci_low": r.sensitivity_at_frozen_threshold_ci_low,
                 "sensitivity_ci_high": r.sensitivity_at_frozen_threshold_ci_high,
                 "specificity": r.specificity,
                 "specificity_ci_low": r.specificity_ci_low,
                 "specificity_ci_high": r.specificity_ci_high})
pd.DataFrame(rows).to_csv(R / "phase4_6_2_operating_point_ci.csv", index=False,
                          encoding="utf-8-sig")

lines = [r"\begin{table}[htbp]", r"\centering", r"\scriptsize",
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
    lines.append(f"{SHORT[m]} & {ci(r,'auroc')} & {ci(r,'auprc')} & "
                 f"{ci(r,'sensitivity_at_frozen_threshold')} & {ci(r,'specificity')} & "
                 f"{ci(r,'brier')} \\\\")
lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
(T / "t9_georgia_main.tex").write_text("\n".join(lines), encoding="utf-8")
print("wrote Table 9 + operating-point CSV")
