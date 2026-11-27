# -*- coding: utf-8 -*-
"""Phase 4.5B：Georgia CD 外部指标、记录级 bootstrap 与配对比较。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (average_precision_score, brier_score_loss,  # noqa: E402
                             roc_auc_score)

OUT = ROOT / "outputs/phase4_5_georgia_cd"
R = ROOT / "reports"
N_BOOT = 1000
BOOT_SEED = 20251019
MODELS = ["A-HGB", "B-HGB", "A+B-HGB", "C-original-ResNet1D", "C-original-TCN",
          "C-only-ResNet1D", "C-only-TCN", "C+A+B-ResNet1D", "C+A+B-TCN"]
PAIRS = [
    ("C-original-ResNet1D", "A+B-HGB"),
    ("C-original-TCN", "A+B-HGB"),
    ("C-only-ResNet1D", "A+B-HGB"),
    ("C-only-TCN", "A+B-HGB"),
    ("C+A+B-ResNet1D", "C-only-ResNet1D"),
    ("C+A+B-TCN", "C-only-TCN"),
    ("C-original-ResNet1D", "C-original-TCN"),
]
METRICS = ["auroc", "auprc", "sensitivity_at_frozen_threshold", "specificity", "brier"]


def metrics(y, p, thr):
    pred = (p >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    return {
        "auroc": float(roc_auc_score(y, p)),
        "auprc": float(average_precision_score(y, p)),
        "sensitivity_at_frozen_threshold": tp / (tp + fn) if tp + fn else float("nan"),
        "specificity": tn / (tn + fp) if tn + fp else float("nan"),
        "brier": float(brier_score_loss(y, p)),
    }


def ci(v):
    v = np.asarray([x for x in v if np.isfinite(x)])
    if len(v) < 10:
        return float("nan"), float("nan")
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def main() -> int:
    lst = pd.read_csv(OUT / "manifests/final_test_list.csv", encoding="utf-8-sig")
    ids = lst.record_id.astype(str).to_numpy()
    y = lst.CD_label.to_numpy().astype(int)
    n = len(y)
    long = pd.read_parquet(OUT / "predictions/georgia_cd_predictions_long.parquet")
    assert len(long) == 201528, len(long)
    assert set(long.model_name.unique()) == set(MODELS)
    assert set(long.seed.unique()) == {20251019, 20251020, 20251021}
    assert not long.duplicated(["record_id", "model_name", "seed"]).any()
    assert long.predicted_probability.between(0, 1).all()
    assert np.isfinite(long.predicted_probability).all()
    for m in MODELS:
        for s in (20251019, 20251020, 20251021):
            sub = long[(long.model_name == m) & (long.seed == s)]
            assert len(sub) == n and set(sub.record_id) == set(ids)

    # 逐模型/seed 概率与阈值，严格按 final list 顺序
    p_seed, thr_seed = {}, {}
    for m in MODELS:
        for s in (20251019, 20251020, 20251021):
            sub = long[(long.model_name == m) & (long.seed == s)].set_index("record_id")
            p_seed[(m, s)] = sub.loc[ids, "predicted_probability"].to_numpy(float)
            thr_seed[(m, s)] = float(sub.frozen_threshold.iloc[0])
    p_avg = {m: np.mean([p_seed[(m, s)] for s in (20251019, 20251020, 20251021)], axis=0)
             for m in MODELS}
    thr_avg = {m: float(np.mean([thr_seed[(m, s)] for s in (20251019, 20251020, 20251021)]))
               for m in MODELS}

    rng = np.random.default_rng(BOOT_SEED)
    boot_idx = rng.integers(0, n, size=(N_BOOT, n))
    rows = []
    draws = []
    # 预先计算 seed-averaged 与 per-seed 的 bootstrap
    for agg in ("per_seed", "seed_averaged", "per_seed_mean"):
        for m in MODELS:
            if agg == "per_seed":
                for s in (20251019, 20251020, 20251021):
                    base = metrics(y, p_seed[(m, s)], thr_seed[(m, s)])
                    vals = {k: [] for k in METRICS}
                    for b in boot_idx:
                        try:
                            mm = metrics(y[b], p_seed[(m, s)][b], thr_seed[(m, s)])
                        except ValueError:
                            continue
                        for k in METRICS:
                            vals[k].append(mm[k])
                    row = {"model_name": m, "aggregation": agg, "seed": s,
                           "n": n, "n_pos": int(y.sum()), "n_neg": int((1 - y).sum()),
                           "prevalence": float(y.mean()), "threshold": thr_seed[(m, s)]}
                    for k in METRICS:
                        lo, hi = ci(vals[k])
                        row[k] = base[k]
                        row[f"{k}_ci_low"] = lo
                        row[f"{k}_ci_high"] = hi
                    rows.append(row)
            elif agg == "seed_averaged":
                base = metrics(y, p_avg[m], thr_avg[m])
                vals = {k: [] for k in METRICS}
                for b in boot_idx:
                    try:
                        mm = metrics(y[b], p_avg[m][b], thr_avg[m])
                    except ValueError:
                        continue
                    for k in METRICS:
                        vals[k].append(mm[k])
                    draws.append({"model_name": m, "draw": len(vals["auroc"]) - 1,
                                  **mm})
                row = {"model_name": m, "aggregation": agg, "seed": -1,
                       "n": n, "n_pos": int(y.sum()), "n_neg": int((1 - y).sum()),
                       "prevalence": float(y.mean()), "threshold": thr_avg[m]}
                for k in METRICS:
                    lo, hi = ci(vals[k])
                    row[k] = base[k]
                    row[f"{k}_ci_low"] = lo
                    row[f"{k}_ci_high"] = hi
                rows.append(row)
            else:
                base_seed = [metrics(y, p_seed[(m, s)], thr_seed[(m, s)]) for s in (20251019, 20251020, 20251021)]
                vals = {k: [] for k in METRICS}
                for b in boot_idx:
                    try:
                        mm = [metrics(y[b], p_seed[(m, s)][b], thr_seed[(m, s)])
                              for s in (20251019, 20251020, 20251021)]
                    except ValueError:
                        continue
                    for k in METRICS:
                        vals[k].append(float(np.mean([x[k] for x in mm])))
                row = {"model_name": m, "aggregation": agg, "seed": -1,
                       "n": n, "n_pos": int(y.sum()), "n_neg": int((1 - y).sum()),
                       "prevalence": float(y.mean()), "threshold": float(np.mean(
                           [thr_seed[(m, s)] for s in (20251019, 20251020, 20251021)]))}
                for k in METRICS:
                    row[k] = float(np.mean([x[k] for x in base_seed]))
                    row[f"{k}_seed_sd"] = float(np.std([x[k] for x in base_seed], ddof=1))
                    lo, hi = ci(vals[k])
                    row[f"{k}_ci_low"] = lo
                    row[f"{k}_ci_high"] = hi
                rows.append(row)
    met = pd.DataFrame(rows)
    met["model_name"] = pd.Categorical(met["model_name"], MODELS, ordered=True)
    met = met.sort_values(["aggregation", "model_name", "seed"]).reset_index(drop=True)
    met.to_csv(R / "phase4_5B_georgia_metric_summary.csv", index=False,
               encoding="utf-8-sig")
    met.to_csv(OUT / "metrics/georgia_cd_metric_summary.csv", index=False,
               encoding="utf-8-sig")
    pd.DataFrame(draws).to_csv(R / "phase4_5B_georgia_bootstrap_draws.csv",
                               index=False, encoding="utf-8-sig")

    # 配对 bootstrap：first-named minus second-named
    pair_rows = []
    for first, second in PAIRS:
        for metric in METRICS:
            d = []
            for b in boot_idx:
                try:
                    a = metrics(y[b], p_avg[first][b], thr_avg[first])[metric]
                    c = metrics(y[b], p_avg[second][b], thr_avg[second])[metric]
                except ValueError:
                    continue
                if np.isfinite(a) and np.isfinite(c):
                    d.append(a - c)
            d = np.asarray(d)
            obs = metrics(y, p_avg[first], thr_avg[first])[metric] - \
                metrics(y, p_avg[second], thr_avg[second])[metric]
            lo, hi = ci(d)
            p = 2 * min((d <= 0).mean(), (d >= 0).mean()) if len(d) else float("nan")
            pair_rows.append({"comparison": f"{first} minus {second}",
                              "first": first, "second": second, "metric": metric,
                              "delta": float(obs), "ci_low": lo, "ci_high": hi,
                              "p_value": float(min(1.0, p)) if np.isfinite(p) else float("nan"),
                              "n_boot": int(len(d)),
                              "ci_95": f"[{lo:.4f}, {hi:.4f}]",
                              "delta_convention": "first-named minus second-named"})
    pair = pd.DataFrame(pair_rows)
    pair.to_csv(R / "phase4_5B_georgia_pairwise_comparison.csv", index=False,
                encoding="utf-8-sig")
    pair.to_csv(OUT / "metrics/georgia_cd_pairwise_comparison.csv", index=False,
                encoding="utf-8-sig")

    # 与 PTB-XL fold 10 的独立对比（描述性，不做统计合并）
    f10 = pd.read_csv(ROOT / "outputs/phase3_final_test/predictions/fold10_predictions.csv",
                      encoding="utf-8-sig")
    f10 = f10[f10.task == "CD"].copy()
    f10_p = f10.pivot_table(index=["ecg_id", "y"], columns=["model", "seed"],
                            values="prob")
    f10_t = f10.groupby(["model", "seed"]).threshold.first()
    f10_rows = []
    for m in MODELS:
        key = {"A-HGB": "A-hgb", "B-HGB": "B-hgb", "A+B-HGB": "A+B-hgb",
               "C-original-ResNet1D": "C-original-resnet",
               "C-original-TCN": "C-original-tcn",
               "C-only-ResNet1D": "C-only-resnet", "C-only-TCN": "C-only-tcn",
               "C+A+B-ResNet1D": "C+A+B-resnet", "C+A+B-TCN": "C+A+B-tcn"}[m]
        ps = [f10_p[(key, s)].to_numpy(float) for s in (20251019, 20251020, 20251021)]
        yy = f10_p.index.get_level_values("y").to_numpy(int)
        pp = np.mean(ps, axis=0)
        tt = float(np.mean([f10_t.loc[(key, s)] for s in (20251019, 20251020, 20251021)]))
        mm = metrics(yy, pp, tt)
        ga = met[(met.model_name == m) & (met.aggregation == "seed_averaged")].iloc[0]
        f10_rows.append({"model_name": m, "fold10_n": len(yy),
                         "fold10_n_pos": int(yy.sum()), "fold10_prevalence": float(yy.mean()),
                         "fold10_threshold_mean": tt,
                         **{f"fold10_{k}": v for k, v in mm.items()},
                         "georgia_n": n, "georgia_n_pos": int(y.sum()),
                         "georgia_prevalence": float(y.mean()),
                         "georgia_threshold_mean": float(ga.threshold),
                         **{f"georgia_{k}": float(ga[k]) for k in METRICS},
                         **{f"delta_georgia_minus_fold10_{k}": float(ga[k]) - mm[k]
                            for k in METRICS}})
    comp = pd.DataFrame(f10_rows)
    comp.to_csv(R / "phase4_5B_georgia_vs_fold10.csv", index=False, encoding="utf-8-sig")
    print("saved metric/pairwise/fold10 comparison")
    print(met[met.aggregation == "seed_averaged"][["model_name", "auroc", "auprc",
          "sensitivity_at_frozen_threshold", "specificity", "brier"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
