# -*- coding: utf-8 -*-
"""D′ 阶段 2：在冻结 embedding 上训练 4 组融合 head，产出 OOF 预测。

流程（每个 task/seed/arch/fold/group）：
  1. 用 backbone-a 的 inner_tr/inner_va embedding + A/B → head 选择（早停），得 best_epoch；
  2. 用 backbone-b 的 tr/va embedding，重新 fit A/B 预处理（P_tr），按 best_epoch 训练新 head；
  3. 阈值：P_tr 预测的 90% 特异度；预测 P_va。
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

from src.dprime.core import (build_matrix, fit_head_fixed, predict_head,  # noqa: E402
                             sha256_file, train_head)
from src.ecgbase.config import dump_json, load_project_config  # noqa: E402
from src.evaluation.metrics import threshold_at_specificity  # noqa: E402

cfg = load_project_config()
exp = yaml.safe_load((ROOT / "configs" / "phase2.yaml").read_text(encoding="utf-8"))
OUT = ROOT / "outputs" / "phase2_dprime"
EMB = OUT / "embeddings"
CKPT = OUT / "checkpoints"
META = OUT / "metrics"
for d in (CKPT, META, OUT / "predictions"):
    d.mkdir(parents=True, exist_ok=True)

GROUPS = ["C-only", "C+A", "C+B", "C+A+B"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--archs", nargs="*", default=None)
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--folds", nargs="*", type=int, default=None)
    args = ap.parse_args()

    tasks = args.tasks or exp["labels"]
    archs = args.archs or ["resnet", "tcn"]
    seeds = args.seeds or exp["seeds"]
    fold_filter = args.folds

    A = pd.read_parquet(cfg.data_root / "features_A.parquet")
    B = pd.read_parquet(cfg.data_root / "features_B.parquet")
    labels = pd.read_parquet(cfg.data_root / "labels.parquet")

    pred_rows, run_rows, t_all = [], [], time.time()
    for task in tasks:
        for seed in seeds:
            folds = pd.read_csv(cfg.data_root / f"folds_{task}_seed{seed}.csv", index_col=0)
            y = folds[task].to_numpy().astype(int)
            fr = folds["cv_fold"].to_numpy()
            for k in sorted(np.unique(fr)):
                if fold_filter and int(k) not in fold_filter:
                    continue
                for arch in archs:
                    tag = f"{task}_{seed}_{int(k)}_{arch}"
                    za = np.load(EMB / f"{tag}_a.npz")
                    zb = np.load(EMB / f"{tag}_b.npz")
                    itr, iva = za["inner_tr_idx"], za["inner_va_idx"]
                    tr, va = zb["tr_idx"], zb["va_idx"]
                    y_itr = labels.loc[itr, task].to_numpy().astype(int)
                    y_iva = labels.loc[iva, task].to_numpy().astype(int)
                    y_tr = labels.loc[tr, task].to_numpy().astype(int)
                    y_va = labels.loc[va, task].to_numpy().astype(int)
                    assert len(np.intersect1d(itr, iva)) == 0
                    assert len(np.intersect1d(tr, va)) == 0
                    for group in GROUPS:
                        t0 = time.time()
                        X_itr, st = build_matrix(za["inner_tr_emb"], itr, A, B, group)
                        X_iva, _ = build_matrix(za["inner_va_emb"], iva, A, B, group, pre=st)
                        head_a, info = train_head(X_itr, y_itr, X_iva, y_iva,
                                                  seed=int(seed) + int(k) + 1)
                        # 最终 head：重新 fit 预处理于 P_tr，使用 backbone-b embedding
                        X_tr, st2 = build_matrix(zb["tr_emb"], tr, A, B, group)
                        X_va, _ = build_matrix(zb["va_emb"], va, A, B, group, pre=st2)
                        head_b = fit_head_fixed(X_tr, y_tr, epochs=int(info["best_epoch"]),
                                                seed=int(seed) + int(k) + 2)
                        p_tr = predict_head(head_b, X_tr)
                        thr = threshold_at_specificity(y_tr, p_tr, 0.90)
                        p_va = predict_head(head_b, X_va)
                        ck = CKPT / f"head_{tag}_{group.replace('+','')}.pt"
                        torch.save({"state_dict": head_b.state_dict(), "group": group,
                                    "best_epoch": info["best_epoch"]}, ck)
                        for eid, p in zip(va, p_va):
                            pred_rows.append({"task": task, "seed": int(seed), "arch": arch,
                                              "group": group, "ecg_id": int(eid),
                                              "patient_id": int(folds.loc[eid, "patient_id"]),
                                              "y": int(labels.loc[eid, task]),
                                              "prob": float(p), "threshold": float(thr)})
                        run_rows.append({"task": task, "seed": int(seed), "fold": int(k),
                                         "arch": arch, "group": group,
                                         "head_best_epoch": int(info["best_epoch"]),
                                         "head_inner_auroc": float(info["best_auroc"]),
                                         "fusion_dim": int(X_tr.shape[1]),
                                         "seconds": round(time.time() - t0, 1),
                                         "threshold": float(thr),
                                         "head_ckpt_sha256": sha256_file(ck)})
                        print(f"[{task} s={seed} f={k} {arch} {group:6s}] "
                              f"ep={info['best_epoch']} inner={info['best_auroc']:.3f} "
                              f"{time.time()-t0:.1f}s", flush=True)

    pd.DataFrame(pred_rows).to_csv(OUT / "predictions" / "oof_predictions.csv",
                                   index=False, encoding="utf-8-sig")
    pd.DataFrame(run_rows).to_csv(META / "head_run_log.csv", index=False, encoding="utf-8-sig")
    dump_json({"runs": len(run_rows), "elapsed_min": round((time.time() - t_all) / 60, 1)},
              META / "head_build_manifest.json")
    print(f"done {len(run_rows)} head runs in {(time.time()-t_all)/60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
