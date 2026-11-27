# -*- coding: utf-8 -*-
"""阶段 3：标签构建、数量核对、患者级交叉验证折。

输入：PTB-XL 元数据 + scp_statements（只读）
输出：
  data/phase1/labels.parquet
  data/phase1/folds_{task}_seed{seed}.csv
  data/phase1/fold_summary.csv
  data/phase1/label_summary.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.ecgbase import labels as lab  # noqa: E402
from src.ecgbase.config import dump_json, load_experiment_config, load_project_config  # noqa: E402
from src.ecgbase.splits import (assert_patient_isolation, fold_summary,  # noqa: E402
                                load_ptbxl_metadata, patient_grouped_folds)


def main() -> int:
    cfg = load_project_config()
    exp = load_experiment_config()
    out = cfg.data_root
    out.mkdir(parents=True, exist_ok=True)

    db = pd.read_csv(cfg.ptbxl_root / "ptbxl_database.csv", index_col="ecg_id")
    st = lab.load_scp_statements(cfg.ptbxl_root / "scp_statements.csv")
    labels = lab.build_label_table(db, st)
    got = lab.verify_counts(labels)

    labels["in_cv_pool"] = labels["strat_fold"].isin(exp["data"]["folds_train"]).astype(int)
    labels["is_val9"] = (labels["strat_fold"] == exp["data"]["fold_val"]).astype(int)
    labels["is_test10"] = (labels["strat_fold"] == exp["data"]["fold_test"]).astype(int)
    labels.index.name = "ecg_id"
    labels.to_parquet(out / "labels.parquet")

    pool = labels[(labels["in_cv_pool"] == 1) &
                  ((labels["has_diagnostic"] == 1) if exp["data"]["exclude_no_diagnostic"] else True)].copy()
    excluded_no_diag = int(((labels["in_cv_pool"] == 1) & (labels["has_diagnostic"] == 0)).sum())

    summary = {
        "label_counts_full": got,
        "n_records": int(len(labels)),
        "n_patients": int(labels["patient_id"].nunique()),
        "cv_pool_records": int(len(pool)),
        "cv_pool_patients": int(pool["patient_id"].nunique()),
        "excluded_no_diagnostic_in_pool": excluded_no_diag,
        "folds": exp["data"]["folds_train"],
        "cv_folds": exp["data"]["cv_folds"],
        "seeds": exp["evaluation"]["seeds"],
        "per_task": {},
    }

    fold_rows = []
    for task in exp["labels"]:
        y = pool[task].to_numpy()
        groups = pool["patient_id"].to_numpy()
        summary["per_task"][task] = {
            "n": int(len(pool)), "positive": int(y.sum()), "negative": int(len(y) - y.sum()),
            "prevalence": round(float(y.mean()), 4),
            "n_patients": int(pool["patient_id"].nunique()),
        }
        for seed in exp["evaluation"]["seeds"]:
            folds = patient_grouped_folds(y, groups, n_splits=exp["data"]["cv_folds"], seed=int(seed))
            assign = pd.Series(index=pool.index, dtype="int64")
            for k, (_, va) in enumerate(folds):
                assign.iloc[va] = k
            if assign.isna().any():
                raise AssertionError("存在未分配折的记录")
            tmp = pool.copy()
            tmp["cv_fold"] = assign
            assert_patient_isolation(tmp)          # 患者不得跨折
            tmp[["patient_id", "MI", "CD", "cv_fold"]].to_csv(
                out / f"folds_{task}_seed{seed}.csv", encoding="utf-8-sig")
            for row in fold_summary(tmp, folds, task):
                row.update({"task": task, "seed": int(seed)})
                fold_rows.append(row)
            # 折间阳性率极差
            rates = [row["n_positive"] / max(row["n_records"], 1) for row in
                     fold_summary(tmp, folds, task)]
            summary["per_task"][task][f"seed{seed}"] = {
                "fold_positive_rates": [round(r, 4) for r in rates],
                "fold_positive_rate_range": round(max(rates) - min(rates), 4),
                "fold_sizes": [row["n_records"] for row in fold_summary(tmp, folds, task)],
            }

    fold_df = pd.DataFrame(fold_rows)
    fold_df.to_csv(out / "fold_summary.csv", index=False, encoding="utf-8-sig")
    dump_json(summary, out / "label_summary.json")

    (out / "label_summary.md").write_text(
        "# 标签与交叉验证折摘要\n\n"
        f"- 全库：{summary['n_records']} 条记录 / {summary['n_patients']} 名患者\n"
        f"- CV 池（fold 1-8，排除无诊断编码）：{summary['cv_pool_records']} 条 / "
        f"{summary['cv_pool_patients']} 名患者（排除 {excluded_no_diag} 条）\n"
        + "\n".join(f"- {t}: n={v['n']}, 阳性={v['positive']} ({v['prevalence']:.1%}), "
                    f"患者={v['n_patients']}" for t, v in summary["per_task"].items() if isinstance(v, dict) and "n" in v),
        encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_task"}, ensure_ascii=False, indent=1))
    for t, v in summary["per_task"].items():
        print(t, v["n"], v["positive"], v["prevalence"])
        for s in exp["evaluation"]["seeds"]:
            print("  seed", s, "rate_range", v[f"seed{s}"]["fold_positive_rate_range"],
                  "sizes", v[f"seed{s}"]["fold_sizes"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
