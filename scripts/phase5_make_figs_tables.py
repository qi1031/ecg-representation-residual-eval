# -*- coding: utf-8 -*-
"""Generate publication-grade 300-DPI figures and LaTeX tables for Phase 5
(Linear Representation Probing + End-to-End Joint ResNet1D Fusion Control)."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
P5 = ROOT / "outputs" / "phase5_supplementary"
SUB = ROOT / "paper" / "jelc_submission"

# ------------------------------------------------------------------
# Load all verified ground-truth CSVs
# ------------------------------------------------------------------
prob_fam = pd.read_csv(P5 / "probing" / "probing_family_summary.csv")
prob_sub = pd.read_csv(P5 / "probing" / "probing_subgroup_summary.csv")
prob_feat = pd.read_csv(P5 / "probing" / "probing_summary_by_feature.csv")
prob_corr = pd.read_csv(P5 / "probing" / "probing_relevance_correlation.csv")
prob_spec = pd.read_csv(P5 / "probing" / "probing_task_specificity_resnet.csv")

e2e_cv_agg = pd.read_csv(P5 / "e2e_fusion" / "e2e_cv_aggregate.csv")
e2e_cv_del = pd.read_csv(P5 / "e2e_fusion" / "e2e_cv_delta_summary.csv")
e2e_f10_met = pd.read_csv(P5 / "e2e_fusion" / "e2e_fold10_metrics.csv")
e2e_f10_del = pd.read_csv(P5 / "e2e_fusion" / "e2e_fold10_deltas.csv")

# Frozen ResNet1D residual results (for direct visual comparison in Fig 9)
dprime_del = pd.read_csv(ROOT / "outputs" / "phase2_dprime" / "metrics" / "delta_summary.csv")
f10_del = pd.read_csv(ROOT / "outputs" / "phase3_final_test" / "metrics" / "fold10_deltas.csv")

# Clean human-readable labels for top features in Fig 8(b)
FEAT_LABELS = {
    "pr_ms": "PR interval (ms)",
    "s_v1_mv": "V1 S-wave depth (mV)",
    "q_avf_mv": "aVF Q-wave depth (mV)",
    "qrs_dur_ms": "QRS duration (ms)",
    "rr_rmssd_ms": "RR RMSSD (ms)",
    "rr_sd_ms": "RR SD (ms)",
    "r_avl_mv": "aVL R-wave amp. (mV)",
    "t_v5_mv": "V5 T-wave amp. (mV)",
    "r_amp_max_mv": "Max R-wave amp. (mV)",
    "t_inv_leads": "Inverted T-wave leads",
    "r_v5_mv": "V5 R-wave amp. (mV)",
    "st_v5_mv": "V5 ST level (mV)",
}

# ------------------------------------------------------------------
# FIGURE 8: Representation Probing (2 panels)
# ------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.7), gridspec_kw={"width_ratios": [1.15, 1.0]})

# Panel (a): Subgroup mean R^2 across ResNet1D & TCN (MI and CD)
order_sub = [
    "Global morphology",
    "Lead-specific amp/ST",
    "Axes & voltage",
    "ST/T repolarization",
    "Rhythm & intervals",
    "Welch spectral",
    "Spatial spectral contrast",
    "Wavelet sub-band",
]
short_sub = [
    "Global morph. (A, 6)",
    "Lead amp/ST (A, 10)",
    "Axes & voltage (A, 4)",
    "ST/T repol. (A, 6)",
    "Rhythm & int. (A, 8)",
    "Welch spectral (B, 8)",
    "Spatial spect. (B, 3)",
    "Wavelet bands (B, 13)",
]

y_pos = np.arange(len(order_sub))
bar_h = 0.19
series_cfg = [
    ("MI", "resnet", "ResNet1D (MI)", "#3b6ea5", -1.5 * bar_h),
    ("CD", "resnet", "ResNet1D (CD)", "#7ca6d1", -0.5 * bar_h),
    ("MI", "tcn",    "TCN (MI)",      "#d96b38", +0.5 * bar_h),
    ("CD", "tcn",    "TCN (CD)",      "#f0a875", +1.5 * bar_h),
]

for task, arch, lbl, col, offset in series_cfg:
    sub = prob_sub[(prob_sub.task == task) & (prob_sub.arch == arch)].set_index("subgroup")
    vals = [float(sub.loc[s, "r2_mean"]) for s in order_sub]
    ax1.barh(y_pos + offset, vals, height=bar_h, color=col, label=lbl, edgecolor="none")

ax1.axhline(4.5, color="#888888", linestyle="--", linewidth=0.8, alpha=0.8)
ax1.set_yticks(y_pos)
ax1.set_yticklabels(short_sub, fontsize=8.5)
ax1.invert_yaxis()
ax1.set_xlabel(r"Mean out-of-fold linear probing $R^2$ (3 seeds $\times$ 5 folds)")
ax1.set_xlim(0.0, 0.90)
ax1.grid(axis="x", linestyle=":", alpha=0.5)
ax1.legend(loc="lower right", fontsize=7.8, frameon=True, framealpha=0.92)
ax1.set_title("(a) Linear decodability by feature subgroup", fontsize=10, fontweight="bold", pad=8)

# Panel (b): Task-specificity shift (ResNet1D CD R^2 - MI R^2)
top_cd = prob_spec.sort_values("CD_minus_MI", ascending=False).head(6)
top_mi = prob_spec.sort_values("CD_minus_MI", ascending=True).head(6).iloc[::-1]
comb = pd.concat([top_cd, top_mi], ignore_index=True)

y2 = np.arange(len(comb))
diffs = comb["CD_minus_MI"].to_numpy()
colors = ["#2b7a78" if v > 0 else "#c8553d" for v in diffs]
labels2 = [FEAT_LABELS.get(f, f) for f in comb["feature"]]

ax2.axvline(0.0, color="#333333", linewidth=0.9)
ax2.barh(y2, diffs, height=0.62, color=colors, alpha=0.9)
for i, v in enumerate(diffs):
    ha = "left" if v >= 0 else "right"
    pad = 0.007 if v >= 0 else -0.007
    ax2.text(v + pad, i, f"{v:+.3f}", va="center", ha=ha, fontsize=7.8, color="#222222")

ax2.axhline(5.5, color="#888888", linestyle="--", linewidth=0.8, alpha=0.7)
ax2.set_yticks(y2)
ax2.set_yticklabels(labels2, fontsize=8.5)
ax2.invert_yaxis()
ax2.set_xlim(-0.25, 0.35)
ax2.set_xlabel(r"ResNet1D probing shift ($\Delta R^2 = R^2_{\mathrm{CD}} - R^2_{\mathrm{MI}}$)")
ax2.grid(axis="x", linestyle=":", alpha=0.5)
from matplotlib.patches import Patch
ax2.legend(
    handles=[
        Patch(facecolor="#2b7a78", alpha=0.9, label="Higher in CD (conduction)"),
        Patch(facecolor="#c8553d", alpha=0.9, label="Higher in MI (repol. / amp.)"),
    ],
    loc="lower right", fontsize=7.8, frameon=True, framealpha=0.95,
)
ax2.set_title("(b) Task-specific representation shifts (ResNet1D)", fontsize=10, fontweight="bold", pad=8)

fig.tight_layout(w_pad=2.2)
fig.savefig(SUB / "fig8_probing.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------------------
# FIGURE 9: Frozen vs. End-to-End Joint Fusion Forest Plot (ResNet1D)
# ------------------------------------------------------------------
def get_frozen_cv(task):
    r = dprime_del[(dprime_del.task == task) & (dprime_del.arch == "resnet") &
                   (dprime_del.comparison == "C+A+B - C-only")].iloc[0]
    return float(r.auroc_delta), float(r.auroc_ci_low), float(r.auroc_ci_high)

def get_frozen_f10(task):
    r = f10_del[(f10_del.task == task) &
                (f10_del.comparison == "C+A+B-resnet - C-only-resnet")].iloc[0]
    return float(r.delta), float(r.ci_low), float(r.ci_high)

def get_e2e_cv(task):
    r = e2e_cv_del[e2e_cv_del.task == task].iloc[0]
    return float(r.auroc_delta), float(r.auroc_ci_low), float(r.auroc_ci_high)

def get_e2e_f10(task):
    r = e2e_f10_del[(e2e_f10_del.task == task) & (e2e_f10_del.metric == "auroc")].iloc[0]
    return float(r.delta), float(r.ci_low), float(r.ci_high)

forest_rows = [
    ("MI · CV (frozen backbone)",       *get_frozen_cv("MI"),  "frozen"),
    ("MI · CV (end-to-end joint)",      *get_e2e_cv("MI"),     "e2e"),
    ("MI · Fold 10 (frozen backbone)",  *get_frozen_f10("MI"), "frozen"),
    ("MI · Fold 10 (end-to-end joint)", *get_e2e_f10("MI"),    "e2e"),
    ("CD · CV (frozen backbone)",       *get_frozen_cv("CD"),  "frozen"),
    ("CD · CV (end-to-end joint)",      *get_e2e_cv("CD"),     "e2e"),
    ("CD · Fold 10 (frozen backbone)",  *get_frozen_f10("CD"), "frozen"),
    ("CD · Fold 10 (end-to-end joint)", *get_e2e_f10("CD"),    "e2e"),
]

fig, ax = plt.subplots(figsize=(8.6, 4.4))
y_f = np.arange(len(forest_rows))
for i, (lbl, d, lo, hi, kind) in enumerate(forest_rows):
    col = "#3b6ea5" if kind == "frozen" else "#c8553d"
    marker = "o" if kind == "frozen" else "s"
    ax.errorbar(d, i, xerr=[[d - lo], [hi - d]], fmt=marker, color=col,
                ecolor=col, elinewidth=1.7, capsize=3.5, markersize=5.8,
                label=("Frozen backbone (C+A+B − C-only)" if i == 0 else
                       "End-to-end joint (E2E-C+A+B − E2E-C-only)" if i == 1 else None))
    ax.text(0.0112, i, f"{d:+.4f}  [{lo:+.4f}, {hi:+.4f}]",
            va="center", ha="left", fontsize=8.0, color="#222222", family="monospace")

ax.axvline(0.0, color="#444444", linestyle="--", linewidth=0.9)
ax.axvline(0.01, color="#b22222", linestyle=":", linewidth=1.35)
ax.text(0.0097, -0.55, "0.01 gate", color="#b22222",
        fontsize=7.8, va="bottom", ha="right", fontweight="bold")
ax.axhline(3.5, color="#bbbbbb", linestyle="-", linewidth=0.7)

ax.set_yticks(y_f)
ax.set_yticklabels([r[0] for r in forest_rows], fontsize=8.8)
ax.set_ylim(-0.85, 7.6)
ax.invert_yaxis()
ax.set_xlim(-0.0102, 0.0225)
ax.set_xticks([-0.010, -0.005, 0.000, 0.005, 0.010])
ax.set_xlabel(r"Paired $\Delta$AUROC (95% patient-level bootstrap CI)")
ax.grid(axis="x", linestyle=":", alpha=0.45)
ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.02), ncol=2,
          fontsize=8.2, frameon=True, framealpha=0.95)
fig.suptitle("Frozen-backbone versus end-to-end joint fusion on ResNet1D",
             fontsize=10.5, fontweight="bold", y=0.99)

fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(SUB / "fig9_e2e_fusion.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------------------
# TABLE 11 (main): t11_probing_summary.tex
# ------------------------------------------------------------------
def fmt_m(v, d=3):
    s = f"{v:.{d}f}"
    return s.replace("-", "$-$")

t11_lines = [
    r"\begin{table}[htbp]\centering",
    r"\caption{Linear representation probing of frozen deep ECG embeddings across 5-fold patient-level cross-validation (3 seeds; out-of-fold RidgeCV regression to observed feature values). Spearman $\rho$ tests the rank correlation between each feature's univariate diagnostic AUROC and its embedding probing $R^2$ within each family.}",
    r"\label{tab:probing}",
    r"\scriptsize",
    r"\setlength{\tabcolsep}{4pt}",
    r"\resizebox{\linewidth}{!}{%",
    r"\begin{tabular}{lllrrrrrr}",
    r"\toprule",
    r"Task & Architecture & Family ($n$) & Mean $R^2$ & Median $R^2$ (IQR) & Max $R^2$ & $R^2 \ge 0.50$ & Median $r$ & Relevance $\rho$ ($p$) \\",
    r"\midrule",
]
for task in ("MI", "CD"):
    for arch, arch_lbl in (("resnet", "ResNet1D"), ("tcn", "TCN")):
        for fam, fam_lbl in (("A", "A (34)"), ("B", "B (24)")):
            r = prob_fam[(prob_fam.task == task) & (prob_fam.arch == arch) & (prob_fam.family == fam)].iloc[0]
            scope = "A (Morphology)" if fam == "A" else "B (Spectral)"
            c = prob_corr[(prob_corr.task == task) & (prob_corr.arch == arch) & (prob_corr.scope == scope)].iloc[0]
            p_txt = f"{c.p_value:.3f}" if c.p_value >= 0.001 else "$<0.001$"
            iqr = f"{r.r2_median:.3f} ({r.r2_iqr_lo:.3f}--{r.r2_iqr_hi:.3f})"
            rho_txt = fmt_m(c.spearman_rho, 3)
            t11_lines.append(
                f"{task} & {arch_lbl} & {fam_lbl} & {r.r2_mean:.3f} & {iqr} & "
                f"{r.r2_max:.3f} & {int(r.n_r2_ge_050)}/{int(r.n_features)} & "
                f"{r.pearson_median:.3f} & {rho_txt} ({p_txt}) \\\\"
            )
t11_lines += [
    r"\bottomrule",
    r"\end{tabular}}",
    r"\end{table}",
    "",
]
(SUB / "t11_probing_summary.tex").write_text("\n".join(t11_lines), encoding="utf-8")

# ------------------------------------------------------------------
# TABLE 12 (main): t12_e2e_fusion.tex
# ------------------------------------------------------------------
def fmt_signed(v, d=4):
    if v < 0:
        return f"$-${abs(v):.{d}f}"
    return f"+{v:.{d}f}"

t12_lines = [
    r"\begin{table}[htbp]\centering",
    r"\caption{Post hoc end-to-end joint fusion control on ResNet1D: matched \texttt{E2E-C-only} versus jointly trained \texttt{E2E-C+A+B}. Cross-validation (CV) uses 5 patient-level folds (17{,}084 records, seed 20251019); held-out fold 10 uses 3-seed averaged predictions (2{,}198 records, seeds 20251019--20251021). $\Delta$AUROC is \texttt{E2E-C+A+B} minus \texttt{E2E-C-only} with 95\% patient-level paired bootstrap CI (1{,}000 resamples).}",
    r"\label{tab:e2e}",
    r"\scriptsize",
    r"\setlength{\tabcolsep}{3.5pt}",
    r"\resizebox{\linewidth}{!}{%",
    r"\begin{tabular}{lllrrrrrr}",
    r"\toprule",
    r"Eval. & Task & Model & AUROC & AUPRC & Sens. & Spec. & Brier & $\Delta$AUROC (95\% CI; $p$) \\",
    r"\midrule",
]

for task in ("MI", "CD"):
    r0 = e2e_cv_agg[(e2e_cv_agg.task == task) & (e2e_cv_agg.group == "E2E-C-only")].iloc[0]
    r1 = e2e_cv_agg[(e2e_cv_agg.task == task) & (e2e_cv_agg.group == "E2E-C+A+B")].iloc[0]
    d = e2e_cv_del[e2e_cv_del.task == task].iloc[0]
    p_tex = "$<0.002$" if d.auroc_p_max <= 0 else f"{d.auroc_p_max:.3f}"
    d_str = f"{fmt_signed(d.auroc_delta)} ({fmt_signed(d.auroc_ci_low)} to {fmt_signed(d.auroc_ci_high)}; $p={p_tex}$)" if d.auroc_p_max > 0 else f"{fmt_signed(d.auroc_delta)} ({fmt_signed(d.auroc_ci_low)} to {fmt_signed(d.auroc_ci_high)}; $p<0.002$)"
    t12_lines.append(
        f"CV & {task} & E2E-C-only & {r0.auroc_mean:.4f} & {r0.auprc_mean:.4f} & "
        f"{r0.sens_mean:.4f} & {r0.spec_mean:.4f} & {r0.brier_mean:.4f} & --- \\\\"
    )
    t12_lines.append(
        f"CV & {task} & E2E-C+A+B & {r1.auroc_mean:.4f} & {r1.auprc_mean:.4f} & "
        f"{r1.sens_mean:.4f} & {r1.spec_mean:.4f} & {r1.brier_mean:.4f} & {d_str} \\\\"
    )

t12_lines.append(r"\midrule")

for task in ("MI", "CD"):
    r0 = e2e_f10_met[(e2e_f10_met.task == task) & (e2e_f10_met.group == "E2E-C-only")].iloc[0]
    r1 = e2e_f10_met[(e2e_f10_met.task == task) & (e2e_f10_met.group == "E2E-C+A+B")].iloc[0]
    d = e2e_f10_del[(e2e_f10_del.task == task) & (e2e_f10_del.metric == "auroc")].iloc[0]
    d_str = f"{fmt_signed(d.delta)} ({fmt_signed(d.ci_low)} to {fmt_signed(d.ci_high)}; $p={d.p_value:.3f}$)"
    t12_lines.append(
        f"Fold 10 & {task} & E2E-C-only & {r0.auroc:.4f} & {r0.auprc:.4f} & "
        f"{r0.sensitivity_at_90spec:.4f} & {r0.observed_specificity:.4f} & {r0.brier:.4f} & --- \\\\"
    )
    t12_lines.append(
        f"Fold 10 & {task} & E2E-C+A+B & {r1.auroc:.4f} & {r1.auprc:.4f} & "
        f"{r1.sensitivity_at_90spec:.4f} & {r1.observed_specificity:.4f} & {r1.brier:.4f} & {d_str} \\\\"
    )

t12_lines += [
    r"\bottomrule",
    r"\end{tabular}}",
    r"\end{table}",
    "",
]
(SUB / "t12_e2e_fusion.tex").write_text("\n".join(t12_lines), encoding="utf-8")

# ------------------------------------------------------------------
# TABLE S7 (supplementary): t15_probing_full.tex (all 58 features)
# ------------------------------------------------------------------
piv = prob_feat.pivot(index=["family", "subgroup", "feature"],
                      columns=["arch", "task"], values="r2_mean").reset_index()
piv["res_shift"] = piv[("resnet", "CD")] - piv[("resnet", "MI")]
piv = piv.sort_values(["family", ("resnet", "CD")], ascending=[True, False])

def esc_tex(s: str) -> str:
    return s.replace("_", r"\_").replace("&", r"\&")

t15_lines = [
    r"\begin{table}[htbp]\centering",
    r"\caption{Complete feature-level linear probing $R^2$ (mean across 3 seeds, 5-fold patient-level CV) for all 34 morphological (A) and 24 spectral/wavelet (B) features. $\Delta_{\mathrm{CD}-\mathrm{MI}}$ denotes ResNet1D CD minus ResNet1D MI probing $R^2$.}",
    r"\label{tab:probing_full}",
    r"\tiny",
    r"\setlength{\tabcolsep}{3.2pt}",
    r"\resizebox{\linewidth}{!}{%",
    r"\begin{tabular}{lllrrrrr}",
    r"\toprule",
    r"Fam. & Subgroup & Feature & ResNet1D (MI) & ResNet1D (CD) & TCN (MI) & TCN (CD) & $\Delta_{\mathrm{CD}-\mathrm{MI}}$ (ResNet1D) \\",
    r"\midrule",
]
for _, row in piv.iterrows():
    fam = row["family"].iloc[0] if isinstance(row["family"], pd.Series) else row["family"]
    sub = row["subgroup"].iloc[0] if isinstance(row["subgroup"], pd.Series) else row["subgroup"]
    feat = row["feature"].iloc[0] if isinstance(row["feature"], pd.Series) else row["feature"]
    rm = float(row[("resnet", "MI")])
    rc = float(row[("resnet", "CD")])
    tm = float(row[("tcn", "MI")])
    tc = float(row[("tcn", "CD")])
    sh = float(row["res_shift"].iloc[0] if isinstance(row["res_shift"], pd.Series) else row["res_shift"])
    t15_lines.append(
        f"{fam} & {esc_tex(str(sub))} & \\texttt{{{esc_tex(str(feat))}}} & "
        f"{rm:.3f} & {rc:.3f} & {tm:.3f} & {tc:.3f} & {fmt_signed(sh, 3)} \\\\"
    )
t15_lines += [
    r"\bottomrule",
    r"\end{tabular}}",
    r"\end{table}",
    "",
]
(SUB / "t15_probing_full.tex").write_text("\n".join(t15_lines), encoding="utf-8")

print("Generated fig8_probing.png, fig9_e2e_fusion.png, t11_probing_summary.tex, t12_e2e_fusion.tex, t15_probing_full.tex")
