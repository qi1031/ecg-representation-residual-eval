# -*- coding: utf-8 -*-
"""阶段 4：批量提取 A/B 特征（只处理 CV 池 + fold 9；fold 10 严禁触碰）。

输出：
  data/phase1/features_A.parquet
  data/phase1/features_B.parquet
  data/phase1/feature_meta.parquet
  data/phase1/feature_dictionary.csv
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.ecgbase.config import load_experiment_config, load_project_config  # noqa: E402
from src.features.extract import extract_one  # noqa: E402
from src.features.spec import A_SPEC, B_SPEC, FEATURE_PARAMS  # noqa: E402


def main() -> int:
    cfg = load_project_config()
    exp = load_experiment_config()
    out = cfg.data_root
    labels = pd.read_parquet(out / "labels.parquet")
    meta = pd.read_csv(cfg.ptbxl_root / "ptbxl_database.csv", index_col="ecg_id")

    # 只取 CV 池（fold 1-8）与 fold 9；fold 10 完全冻结
    allowed = labels["in_cv_pool"].eq(1) | labels["is_val9"].eq(1)
    ids = labels.index[allowed].tolist()
    assert not labels.loc[ids, "is_test10"].any(), "fold 10 记录不得进入特征提取"
    print(f"records to extract: {len(ids)} (CV pool + fold9); fold10 excluded: "
          f"{int(labels['is_test10'].sum())}")

    rows = []
    t0 = time.time()
    for k, ecg_id in enumerate(ids, 1):
        rows.append(extract_one(int(ecg_id), meta.loc[ecg_id, "filename_hr"],
                                int(labels.loc[ecg_id, "patient_id"])))
        if k % 2000 == 0:
            el = time.time() - t0
            print(f"  {k}/{len(ids)} elapsed {el/60:.1f} min, eta {el/k*(len(ids)-k)/60:.1f} min",
                  flush=True)

    df = pd.DataFrame(rows).set_index("ecg_id")
    a_cols = [n for n, *_ in A_SPEC]
    b_cols = [n for n, *_ in B_SPEC]
    df[a_cols].to_parquet(out / "features_A.parquet")
    df[b_cols].to_parquet(out / "features_B.parquet")
    df[["patient_id", "ok_A", "ok_B", "n_beats", "fail_reason"]].to_parquet(out / "feature_meta.parquet")

    # 特征字典
    dict_rows = []
    for group, spec, ver in (("A", A_SPEC, "A-v1.0"), ("B", B_SPEC, "B-v1.0")):
        for i, (name, unit, leads, definition, method) in enumerate(spec, 1):
            dict_rows.append({"group": group, "version": ver, "index": i, "feature": name,
                              "unit": unit, "leads": leads, "definition": definition,
                              "method": method})
    d = pd.DataFrame(dict_rows)
    d.to_csv(out / "feature_dictionary.csv", index=False, encoding="utf-8-sig")

    summary = {
        "n_records": int(len(df)),
        "n_A": len(a_cols), "n_B": len(b_cols),
        "ok_A_rate": float(df["ok_A"].mean()), "ok_B_rate": float(df["ok_B"].mean()),
        "a_missing_rate": {c: round(float(df[c].isna().mean()), 4) for c in a_cols},
        "b_missing_rate": {c: round(float(df[c].isna().mean()), 4) for c in b_cols},
        "feature_params": FEATURE_PARAMS,
        "elapsed_min": round((time.time() - t0) / 60, 2),
    }
    import json
    (out / "feature_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"done in {summary['elapsed_min']} min; ok_A={summary['ok_A_rate']:.4f} "
          f"ok_B={summary['ok_B_rate']:.4f}")
    print("A missing (top):", sorted(summary["a_missing_rate"].items(), key=lambda x: -x[1])[:5])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
