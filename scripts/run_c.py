# -*- coding: utf-8 -*-
"""Phase 2 / 路线 C：原始 12 导联 ECG -> ResNet1D / TCN。

- 与 Phase 1 完全相同的患者级 5 折 × 3 seeds
- 内层患者分组验证用于早停（不触碰外层验证折）
- 阈值在训练折样本内预测上按 90% 特异度确定（与 Phase 1 口径一致）
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from src.dl.train import (ECGDataset, group_inner_split, lead_stats,  # noqa: E402
                          predict, train_one)
from src.ecgbase.config import dump_json, load_project_config  # noqa: E402
from src.evaluation.metrics import threshold_at_specificity  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--folds", nargs="*", type=int, default=None)
    args = ap.parse_args()

    cfg = load_project_config()
    exp = yaml.safe_load((ROOT / "configs" / "phase2.yaml").read_text(encoding="utf-8"))
    tasks = args.tasks or exp["labels"]
    models = args.models or ["resnet", "tcn"]
    seeds = args.seeds or exp["seeds"]
    fold_filter = args.folds

    cache = np.load(cfg.data_root / "dl_signals.npy", mmap_mode="r")
    idx_df = pd.read_parquet(cfg.data_root / "dl_index.parquet")
    pos = {int(e): i for i, e in enumerate(idx_df.ecg_id)}
    device = "cuda" if torch.cuda.is_available() else "cpu"

    pred_rows, run_rows = [], []
    out = cfg.output_root.parent / "phase2_c"
    for sub in ("predictions", "metrics", "models", "logs"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    t_all = time.time()
    for task in tasks:
        for seed in seeds:
            folds = pd.read_csv(cfg.data_root / f"folds_{task}_seed{seed}.csv", index_col=0)
            y_all = folds[task].to_numpy().astype(int)
            rows = np.array([pos[int(e)] for e in folds.index])
            fr = folds["cv_fold"].to_numpy()
            for mname in models:
                probs = np.full(len(folds), np.nan)
                thrs = np.full(len(folds), np.nan)
                for k in sorted(np.unique(fr)):
                    if fold_filter and k not in fold_filter:
                        continue
                    tr_o = np.where(fr != k)[0]
                    va_o = np.where(fr == k)[0]
                    tr_i, va_i = group_inner_split(
                        folds["patient_id"].to_numpy()[tr_o], y_all[tr_o],
                        exp["train"]["inner_val_frac"], seed + 1000 + int(k))
                    t0 = time.time()
                    model, info = train_one(
                        cache, rows[tr_o][tr_i], y_all[tr_o][tr_i],
                        rows[tr_o][va_i], y_all[tr_o][va_i],
                        mname, exp["models"][mname], exp["train"], seed=int(seed) + int(k),
                        device=device)
                    # 训练折样本内预测 -> 阈值
                    stats = lead_stats(cache, rows[tr_o])
                    dl_tr = DataLoader(ECGDataset(cache, rows[tr_o], y_all[tr_o], stats),
                                       batch_size=256, shuffle=False)
                    p_tr = predict(model, dl_tr, device)
                    thr = threshold_at_specificity(y_all[tr_o], p_tr,
                                                   exp["evaluation"]["target_specificity"])
                    dl_va = DataLoader(ECGDataset(cache, rows[va_o], y_all[va_o], stats),
                                       batch_size=256, shuffle=False)
                    p_va = predict(model, dl_va, device)
                    probs[va_o] = p_va
                    thrs[va_o] = thr
                    auc = roc_auc_score(y_all[va_o], p_va) if len(np.unique(y_all[va_o])) > 1 else float("nan")
                    dur = time.time() - t0
                    run_rows.append({"task": task, "seed": seed, "model": mname, "fold": int(k),
                                     "n_train": int(len(tr_o)), "n_val": int(len(va_o)),
                                     "best_epoch": info["best_epoch"],
                                     "inner_auroc": info["best_inner_auroc"],
                                     "outer_auroc": float(auc), "seconds": round(dur, 1),
                                     "threshold": float(thr)})
                    print(f"[C {task} seed={seed} {mname} fold={k}] outer_auroc={auc:.4f} "
                          f"best_ep={info['best_epoch']} {dur:.0f}s", flush=True)
                if np.isnan(probs).any():
                    continue
                for i, eid in enumerate(folds.index):
                    pred_rows.append({"task": task, "seed": seed, "model": mname,
                                      "ecg_id": int(eid),
                                      "patient_id": int(folds.loc[eid, "patient_id"]),
                                      "y": int(y_all[i]), "prob": float(probs[i]),
                                      "threshold": float(thrs[i])})
                print(f"[C {task} seed={seed} {mname}] OOF auroc="
                      f"{roc_auc_score(y_all, probs):.4f}", flush=True)

    if pred_rows:
        pd.DataFrame(pred_rows).to_csv(out / "predictions" / "oof_predictions_c.csv",
                                       index=False, encoding="utf-8-sig")
    if run_rows:
        pd.DataFrame(run_rows).to_csv(out / "metrics" / "run_log.csv",
                                      index=False, encoding="utf-8-sig")
    dump_json({"runs": run_rows,
               "elapsed_min": round((time.time() - t_all) / 60, 2),
               "device": device,
               "cudnn_benchmark": True,
               "fold10_used": False},
              out / "metrics" / "run_manifest.json")
    print(f"done in {(time.time()-t_all)/60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
