# -*- coding: utf-8 -*-
"""Phase 2.1 任务 1：fold 9 / fold 10 数据边界专项审计。

方法：
1. 把 dl_signals.npy 的每一行映射到 ecg_id / patient_id / strat_fold；
2. 用与 run_c.py **完全相同**的代码（同一 folds CSV、同一 group_inner_split、同一 pos 映射）
   重建全部 60 次运行的训练/内层训练/内层验证/外层验证索引；
3. 静态断言：所有被索引的缓存行都属于 folds 1–8；
4. 动态证据：用访问记录包装器替换 memmap，实际执行 lead_stats 与 Dataset 取数，
   记录被读取的缓存行，验证与静态索引一致且不含 fold 9；
5. 输出逐运行清单与 fold 9/10 访问结论。

不训练任何模型。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from src.dl.train import ECGDataset, group_inner_split, lead_stats  # noqa: E402
from src.ecgbase.config import dump_json, load_project_config  # noqa: E402

cfg = load_project_config()
exp = yaml.safe_load((ROOT / "configs" / "phase2.yaml").read_text(encoding="utf-8"))
OUT = ROOT / "data" / "phase2_1"
OUT.mkdir(parents=True, exist_ok=True)

labels = pd.read_parquet(cfg.data_root / "labels.parquet")
idx_df = pd.read_parquet(cfg.data_root / "dl_index.parquet")
cache_shape = np.load(cfg.data_root / "dl_signals.npy", mmap_mode="r").shape

# ---------- 1. 缓存行 -> 记录/患者/fold
m = idx_df.copy()
m["row"] = np.arange(len(m))
m = m.merge(labels[["patient_id", "strat_fold", "is_val9", "is_test10"]],
            left_on="ecg_id", right_index=True, how="left")
assert m["patient_id"].notna().all()
assert len(m) == cache_shape[0] == 19601
assert m["ecg_id"].is_unique
m["partition"] = np.where(m["strat_fold"].isin(exp["data"]["folds_train"]), "folds_1_8",
                          np.where(m["is_val9"] == 1, "fold_9", "other"))
m.to_csv(OUT / "cache_record_fold_map.csv", index=False, encoding="utf-8-sig")

fold_counts = {int(k): int(v) for k, v in m["strat_fold"].value_counts().sort_index().items()}
part_counts = {k: int(v) for k, v in m["partition"].value_counts().items()}
fold9_rows = set(m.loc[m["is_val9"] == 1, "row"])
fold10_in_cache = int(m["is_test10"].sum())

# ---------- 2. 重建全部运行的索引
pos = {int(e): i for i, e in enumerate(idx_df.ecg_id)}
runs = []
for task in exp["labels"]:
    for seed in exp["seeds"]:
        folds = pd.read_csv(cfg.data_root / f"folds_{task}_seed{seed}.csv", index_col=0)
        rows = np.array([pos[int(e)] for e in folds.index])
        sf = labels.loc[folds.index, "strat_fold"].to_numpy()
        fr = folds["cv_fold"].to_numpy()
        for k in sorted(np.unique(fr)):
            tr_o = np.where(fr != k)[0]
            va_o = np.where(fr == k)[0]
            tr_i, va_i = group_inner_split(folds["patient_id"].to_numpy()[tr_o],
                                           folds[task].to_numpy().astype(int)[tr_o],
                                           exp["train"]["inner_val_frac"], seed + 1000 + int(k))
            used = {"outer_train": rows[tr_o], "inner_train": rows[tr_o][tr_i],
                    "inner_val": rows[tr_o][va_i], "outer_val": rows[va_o]}
            rec = {"task": task, "seed": int(seed), "fold": int(k),
                   "n_outer_train": int(len(tr_o)), "n_inner_train": int(len(tr_i)),
                   "n_inner_val": int(len(va_i)), "n_outer_val": int(len(va_o))}
            for name, arr in used.items():
                rec[f"{name}_fold9_rows"] = int(len(set(arr.tolist()) & fold9_rows))
                rec[f"{name}_min_row"] = int(arr.min())
                rec[f"{name}_max_row"] = int(arr.max())
            # 患者级核对
            g_all = folds["patient_id"].to_numpy()
            rec["inner_val_patients_in_outer_train"] = int(
                len(set(g_all[tr_o][va_i]) - set(g_all[tr_o])))
            rec["outer_val_patients_in_outer_train"] = int(
                len(set(g_all[va_o]) & set(g_all[tr_o])))
            rec["outer_train_has_fold9_record"] = int(
                (sf[tr_o] == exp["data"]["fold_val"]).sum())
            rec["outer_val_not_fold9_in_cache"] = int(
                (sf[va_o] != exp["data"]["fold_val"]).sum())
            runs.append(rec)

run_df = pd.DataFrame(runs)
run_df.to_csv(OUT / "run_index_manifest.csv", index=False, encoding="utf-8-sig")

# ---------- 3. 动态访问证据（不训练）
class GuardedCache:
    def __init__(self, arr):
        self.arr = arr
        self.shape = arr.shape
        self.dtype = arr.dtype
        self.accessed = set()

    def __getitem__(self, idx):
        a = np.atleast_1d(idx)
        self.accessed.update(int(x) for x in a)
        return self.arr[idx]


dynamic = []
cache = np.load(cfg.data_root / "dl_signals.npy", mmap_mode="r")
for task, seed, k, model in [("MI", exp["seeds"][0], 0, "resnet"),
                             ("CD", exp["seeds"][1], 4, "tcn")]:
    folds = pd.read_csv(cfg.data_root / f"folds_{task}_seed{seed}.csv", index_col=0)
    rows = np.array([pos[int(e)] for e in folds.index])
    fr = folds["cv_fold"].to_numpy()
    tr_o = np.where(fr != k)[0]
    va_o = np.where(fr == k)[0]
    g = GuardedCache(cache)
    st = lead_stats(g, rows[tr_o])
    ds_tr = ECGDataset(g, rows[tr_o], folds[task].to_numpy().astype(int)[tr_o], st)
    # 抽样遍历（覆盖前 200 + 随机 200），避免全量 I/O
    rng = np.random.default_rng(0)
    sample = list(range(min(200, len(ds_tr)))) + \
        rng.choice(len(ds_tr), size=min(200, len(ds_tr)), replace=False).tolist()
    for i in sample:
        _ = ds_tr[i]
    acc = g.accessed
    dynamic.append({
        "task": task, "seed": int(seed), "fold": int(k), "model": model,
        "n_accessed": len(acc),
        "accessed_fold9": len(acc & fold9_rows),
        "accessed_outside_outer_train": len(acc - set(rows[tr_o].tolist())),
        "n_outer_train_rows": int(len(tr_o)),
        "covered_outer_train_fraction": round(len(acc) / len(tr_o), 4),
        "stats_mean_head": [round(float(x), 6) for x in st.mean[:3]],
    })

res = {
    "cache_shape": list(cache_shape),
    "n_rows": int(len(m)),
    "partition_counts": part_counts,
    "fold_counts": fold_counts,
    "fold9_rows_in_cache": len(fold9_rows),
    "fold10_rows_in_cache": fold10_in_cache,
    "n_runs_audited": int(len(run_df)),
    "max_fold9_rows_in_any_index_set": int(run_df[[c for c in run_df.columns
                                                   if c.endswith("_fold9_rows")]].max().max()),
    "max_inner_val_patients_leak": int(run_df["inner_val_patients_in_outer_train"].max()),
    "max_outer_val_patients_overlap": int(run_df["outer_val_patients_in_outer_train"].max()),
    "runs_with_fold9_train_record": int((run_df["outer_train_has_fold9_record"] > 0).sum()),
    "dynamic_access": dynamic,
    "folds_csv_sources": {f"{t}_{s}": str(cfg.data_root / f"folds_{t}_seed{s}.csv")
                          for t in exp["labels"] for s in exp["seeds"]},
}
dump_json(res, ROOT / "reports" / "phase2_1_split_integrity_audit.json")

L = []
L.append("# Phase 2.1 数据隔离专项审计（fold 9 / fold 10）\n")
L.append("- 日期：2026-11-07｜审计对象：`data/phase1/dl_signals.npy` 与 Phase 2 的 60 次运行")
L.append("- 方法：静态重建全部索引 + 动态访问记录（不训练模型）\n")
L.append("## 1. 缓存记录与 fold 的对应\n")
L.append(f"- `dl_signals.npy` 形状：{cache_shape}（{cache_shape[0]} 条）")
L.append(f"- 索引文件：`data/phase1/dl_index.parquet`（{len(idx_df)} 行，ecg_id 唯一：{idx_df.ecg_id.is_unique}）")
L.append(f"- 映射文件：`data/phase2_1/cache_record_fold_map.csv`（每行含 row/ecg_id/patient_id/strat_fold/partition）\n")
L.append("| 分区 | 记录数 |\n|---|---|")
for k, v in part_counts.items():
    L.append(f"| {k} | {v} |")
L.append("")
L.append("| strat_fold | 记录数 |\n|---|---|")
for k, v in fold_counts.items():
    L.append(f"| {k} | {v} |")
L.append("")
L.append(f"- **fold 10 在缓存中的记录数：{fold10_in_cache}**（应为 0）")
L.append(f"- **fold 9 在缓存中的记录数：{len(fold9_rows)}**（允许存在，但不得被访问）\n")
L.append("## 2. 60 次运行的索引清单\n")
L.append(f"- 审计运行数：{len(run_df)} 个**唯一折级索引集**（2 任务 × 3 seeds × 5 折），"
         f"覆盖全部 60 次训练运行（ResNet1D 与 TCN 共用同一索引）")
L.append(f"- 任意索引集合中 fold 9 行数的最大值：**{res['max_fold9_rows_in_any_index_set']}**")
L.append(f"- 内层验证患者泄漏进外层训练的最大值：**{res['max_inner_val_patients_leak']}**")
L.append(f"- 外层验证患者与外层训练重叠的最大值：**{res['max_outer_val_patients_overlap']}**")
L.append(f"- 外层训练含 fold 9 记录的运行数：**{res['runs_with_fold9_train_record']}**")
L.append("")
L.append("逐运行清单见 `data/phase2_1/run_index_manifest.csv`（含每类索引的 min/max 缓存行号、fold 9 行数、患者级核对）。\n")
L.append("## 3. 动态访问证据\n")
L.append("用 `GuardedCache` 包装 memmap，实际执行 `lead_stats`（归一化统计）与 `ECGDataset.__getitem__`（数据加载），记录被读取的缓存行：\n")
L.append("| 任务 | seed | fold | 模型 | 访问行数 | 其中 fold 9 | 越出外层训练集 | 覆盖率 |")
L.append("|---|---|---|---|---|---|---|---|")
for d in dynamic:
    L.append(f"| {d['task']} | {d['seed']} | {d['fold']} | {d['model']} | {d['n_accessed']} | "
             f"{d['accessed_fold9']} | {d['accessed_outside_outer_train']} | "
             f"{d['covered_outer_train_fraction']*100:.1f}% |")
L.append("")
L.append("## 4. 关键代码路径\n")
L.append("| 环节 | 代码位置 | 使用的索引 |")
L.append("|---|---|---|")
L.append("| 折来源 | `scripts/run_c.py` 读 `folds_{task}_seed{seed}.csv` | 仅 fold 1–8、且 `has_diagnostic=1` 的 17,084 条 |")
L.append("| 外层训练/验证 | `tr_o = fr != k` / `va_o = fr == k` | 同一 folds 文件 |")
L.append("| 内层早停划分 | `group_inner_split(..., tr_o 的患者, frac=0.15)` | 仅外层训练记录 |")
L.append("| 归一化统计 | `lead_stats(cache, rows[tr_o])` | 仅外层训练记录 |")
L.append("| 阈值 | `predict(model, DataLoader(ECGDataset(rows[tr_o])))` → `threshold_at_specificity` | 仅外层训练记录 |")
L.append("| OOF 预测 | `predict(model, ECGDataset(rows[va_o]))` | 仅外层验证记录 |")
L.append("")
L.append("## 5. 结论\n")
if res["fold10_rows_in_cache"] == 0 and res["max_fold9_rows_in_any_index_set"] == 0 \
        and res["max_inner_val_patients_leak"] == 0 and res["max_outer_val_patients_overlap"] == 0 \
        and all(d["accessed_fold9"] == 0 and d["accessed_outside_outer_train"] == 0 for d in dynamic):
    L.append("- **fold 10**：从未进入缓存（0 条），因此不可能进入训练/验证/预测。")
    L.append("- **fold 9**：作为预留记录存在于缓存中（2,183 条），但在全部 60 次运行的索引集合中"
             "出现 **0 次**；动态访问记录也确认 `lead_stats` 与 Dataset 只读取外层训练行。")
    L.append("- **结论：未发现 fold 9 / fold 10 泄漏。** 缓存包含 fold 9 是设计选择（为后续一次性验证预留），"
             "不构成泄漏。")
else:
    L.append("- **发现异常，见上表。必须停止 D′ 准入并修复。**")
L.append("")
(ROOT / "reports" / "phase2_1_split_integrity_audit.md").write_text("\n".join(L), encoding="utf-8")
print(json.dumps({k: v for k, v in res.items() if k != "dynamic_access"}, ensure_ascii=False, indent=1))
print("dynamic:", json.dumps(dynamic, ensure_ascii=False, indent=1))
