# -*- coding: utf-8 -*-
"""Phase 4.1 样本量交叉核对：全部数字从 labels.parquet / folds / 预测文件重算。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.ecgbase.config import dump_json, load_project_config  # noqa: E402

cfg = load_project_config()
R = ROOT / "reports"
labels = pd.read_parquet(cfg.data_root / "labels.parquet")

rows = []


def add(scope, partition, definition, records, patients, pos_mi=None, pos_cd=None, note=""):
    rows.append({"scope": scope, "partition": partition, "definition": definition,
                 "records": int(records), "patients": int(patients),
                 "MI_positive": None if pos_mi is None else int(pos_mi),
                 "CD_positive": None if pos_cd is None else int(pos_cd),
                 "note": note})


# ---------- 1. 官方分折（原始）
for f in range(1, 11):
    sub = labels[labels.strat_fold == f]
    add("official", f"fold {f}", "all records (official strat_fold)",
        len(sub), sub.patient_id.nunique(), sub.MI.sum(), sub.CD.sum())

# ---------- 2. 无诊断编码
for f in range(1, 11):
    sub = labels[(labels.strat_fold == f) & (labels.has_diagnostic == 0)]
    add("no_diagnostic", f"fold {f}", "records without any diagnostic SCP code",
        len(sub), sub.patient_id.nunique(), 0, 0)

# ---------- 3. 有诊断编码（可用）
for f in range(1, 11):
    sub = labels[(labels.strat_fold == f) & (labels.has_diagnostic == 1)]
    add("analysable", f"fold {f}", "records with >=1 diagnostic SCP code",
        len(sub), sub.patient_id.nunique(), sub.MI.sum(), sub.CD.sum())

# ---------- 4. 汇总分区
def part(name, definition, mask):
    sub = labels[mask]
    add("summary", name, definition, len(sub), sub.patient_id.nunique(), sub.MI.sum(), sub.CD.sum())


part("folds 1-8 (raw)", "all records", labels.strat_fold <= 8)
part("folds 1-8 (CV pool)", "has diagnostic code", (labels.strat_fold <= 8) & (labels.has_diagnostic == 1))
part("fold 9 (raw)", "all records", labels.strat_fold == 9)
part("fold 9 (analysable)", "has diagnostic code", (labels.strat_fold == 9) & (labels.has_diagnostic == 1))
part("folds 1-9 (raw)", "all records", labels.strat_fold <= 9)
part("folds 1-9 (final train)", "has diagnostic code", (labels.strat_fold <= 9) & (labels.has_diagnostic == 1))
part("fold 10 (raw)", "all records", labels.is_test10 == 1)
part("fold 10 (analysable)", "has diagnostic code", (labels.is_test10 == 1) & (labels.has_diagnostic == 1))
part("all", "all records", labels.index == labels.index)

# ---------- 5. Phase 3 预测与指标实际使用
p3 = pd.read_csv(ROOT / "outputs/phase3_final_test/predictions/fold10_predictions.csv")
mani = json.loads((ROOT / "outputs/phase3_final_test/metrics/fold10_prediction_manifest.json")
                  .read_text(encoding="utf-8"))
m3 = pd.read_csv(ROOT / "outputs/phase3_final_test/metrics/fold10_metrics.csv")
ens = m3[m3.aggregation == "seed_ensemble"]

test = labels[labels.is_test10 == 1]
p3_ids = set(p3.ecg_id)
test_ids = set(test.index)
no_diag_test = set(test.index[test.has_diagnostic == 0])

for task in ("MI", "CD"):
    sub = p3[p3.task == task].drop_duplicates("ecg_id")
    n = len(sub)
    pos = int((sub.y == 1).sum())
    add("phase3_predictions", f"{task} task", "unique records with predictions",
        n, sub.patient_id.nunique(), pos if task == "MI" else None,
        pos if task == "CD" else None,
        f"includes {len(set(sub.ecg_id) & no_diag_test)} no-diagnostic records")
    row = ens[ens.task == task].iloc[0]
    sub_all = p3[p3.task == task].drop_duplicates("ecg_id")
    add("phase3_metrics", f"{task} task", "records entering metric computation",
        len(sub_all), sub_all.patient_id.nunique(), int((sub_all.y == 1).sum()), None,
        f"analyze_phase3.py pivots all {len(sub_all)} predicted records; positives={int((sub_all.y==1).sum())}, "
        f"negatives={int((sub_all.y==0).sum())}")

# ---------- 6. 无诊断记录在测试中的分布
nd = labels[(labels.is_test10 == 1) & (labels.has_diagnostic == 0)]
add("phase3_test", "fold 10 no-diagnostic", "excluded from training but present in test file",
    len(nd), nd.patient_id.nunique(), 0, 0,
    "labels MI=0 and CD=0 by construction; they act as negatives in metrics")

# ---------- 7. 一致性检查：预测覆盖
res = {
    "rows": rows,
    "phase3_prediction_records": len(p3_ids),
    "phase3_test_records": len(test_ids),
    "prediction_covers_test": p3_ids == test_ids,
    "manifest_records": mani["n_records"],
    "no_diag_total": int((labels.has_diagnostic == 0).sum()),
    "no_diag_in_test": len(no_diag_test),
    "no_diag_in_test_ids": sorted(int(x) for x in no_diag_test),
    "phase3_metric_n": {t: int(len(p3[(p3.task == t)].drop_duplicates("ecg_id"))) for t in ("MI", "CD")},
    "phase3_metric_pos": {t: int((p3[p3.task == t].drop_duplicates("ecg_id").y == 1).sum())
                          for t in ("MI", "CD")},
}
dump_json(res, R / "phase4_1_sample_count_reconciliation.json")
pd.DataFrame(rows).to_csv(R / "phase4_1_sample_count_reconciliation.csv",
                          index=False, encoding="utf-8-sig")

print(pd.DataFrame(rows)[["scope", "partition", "records", "patients", "MI_positive", "CD_positive"]]
      .to_string(index=False))
print("\nno_diag total", res["no_diag_total"], "in test", res["no_diag_in_test"])
print("pred covers test:", res["prediction_covers_test"],
      "| metric n:", res["phase3_metric_n"], "pos:", res["phase3_metric_pos"])
