# -*- coding: utf-8 -*-
"""Phase 4.5B：配对 bootstrap（一次性计算 5 指标，避免重复排序）。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scripts.phase4_5b_metrics import METRICS, MODELS, PAIRS, ci, metrics  # noqa: E402

OUT = ROOT / "outputs/phase4_5_georgia_cd"
R = ROOT / "reports"
N_BOOT = 1000
BOOT_SEED = 20251019


def main() -> int:
    lst = pd.read_csv(OUT / "manifests/final_test_list.csv", encoding="utf-8-sig")
    ids = lst.record_id.astype(str).to_numpy()
    y = lst.CD_label.to_numpy().astype(int)
    n = len(y)
    long = pd.read_parquet(OUT / "predictions/georgia_cd_predictions_long.parquet")
    p_avg, thr_avg = {}, {}
    for m in MODELS:
        ps = []
        ts = []
        for s in (20251019, 20251020, 20251021):
            sub = long[(long.model_name == m) & (long.seed == s)].set_index("record_id")
            ps.append(sub.loc[ids, "predicted_probability"].to_numpy(float))
            ts.append(float(sub.frozen_threshold.iloc[0]))
        p_avg[m] = np.mean(ps, axis=0)
        thr_avg[m] = float(np.mean(ts))
    rng = np.random.default_rng(BOOT_SEED)
    boot_idx = rng.integers(0, n, size=(N_BOOT, n))
    rows = []
    for first, second in PAIRS:
        obs1 = metrics(y, p_avg[first], thr_avg[first])
        obs2 = metrics(y, p_avg[second], thr_avg[second])
        vals = {k: [] for k in METRICS}
        for b in boot_idx:
            try:
                a = metrics(y[b], p_avg[first][b], thr_avg[first])
                c = metrics(y[b], p_avg[second][b], thr_avg[second])
            except ValueError:
                continue
            for k in METRICS:
                vals[k].append(a[k] - c[k])
        for k in METRICS:
            d = np.asarray(vals[k])
            lo, hi = ci(d)
            p = 2 * min((d <= 0).mean(), (d >= 0).mean()) if len(d) else float("nan")
            rows.append({"comparison": f"{first} minus {second}", "first": first,
                         "second": second, "metric": k,
                         "delta": float(obs1[k] - obs2[k]),
                         "ci_low": lo, "ci_high": hi,
                         "p_value": float(min(1.0, p)) if np.isfinite(p) else float("nan"),
                         "n_boot": int(len(d)), "ci_95": f"[{lo:.4f}, {hi:.4f}]",
                         "delta_convention": "first-named minus second-named"})
    pair = pd.DataFrame(rows)
    pair.to_csv(R / "phase4_5B_georgia_pairwise_comparison.csv", index=False,
                encoding="utf-8-sig")
    pair.to_csv(OUT / "metrics/georgia_cd_pairwise_comparison.csv", index=False,
                encoding="utf-8-sig")
    print(pair[pair.metric.isin(["auroc", "sensitivity_at_frozen_threshold"])]
          [["comparison", "metric", "delta", "ci_low", "ci_high", "p_value"]]
          .to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
