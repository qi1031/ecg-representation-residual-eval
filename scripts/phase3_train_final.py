# -*- coding: utf-8 -*-
"""Phase 3 最终训练：folds 1–9 上重训全部代表性模型并固定阈值。

严格约束：本脚本只读取 folds 1–9；fold 10 的记录既不在特征表也不在 DL 缓存中。
"""
from __future__ import annotations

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
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402

from src.dprime.core import (build_matrix, embed_records, fit_head_fixed,  # noqa: E402
                             predict_backbone, predict_head, sha256_file,
                             train_backbone_fixed)
from src.ecgbase.config import dump_json, load_project_config  # noqa: E402
from src.evaluation.metrics import threshold_at_specificity  # noqa: E402

cfg = load_project_config()
exp = yaml.safe_load((ROOT / "configs" / "phase2.yaml").read_text(encoding="utf-8"))
P3 = ROOT / "outputs" / "phase3_final_test"
for d in ("checkpoints", "metrics", "predictions", "logs"):
    (P3 / d).mkdir(parents=True, exist_ok=True)

prereg = json.loads((ROOT / "reports" / "phase3_final_test_preregistration.json").read_text(encoding="utf-8"))
RULES = prereg["models"]
DET = {"resnet": True, "tcn": False}

labels = pd.read_parquet(cfg.data_root / "labels.parquet")
A = pd.read_parquet(cfg.data_root / "features_A.parquet")
B = pd.read_parquet(cfg.data_root / "features_B.parquet")
cache = np.load(cfg.data_root / "dl_signals.npy", mmap_mode="r")
idx_df = pd.read_parquet(cfg.data_root / "dl_index.parquet")
pos = {int(e): i for i, e in enumerate(idx_df.ecg_id)}

dev = labels[(labels["strat_fold"] <= 9) & (labels["has_diagnostic"] == 1)].copy()
dev_ids = dev.index
assert len(dev_ids) > 0
assert not labels.loc[dev_ids, "is_test10"].any()
assert not (set(dev_ids) - set(A.index)), "缺少 A 特征"
assert not (set(dev_ids) - set(idx_df.ecg_id)), "缺少 DL 缓存"
rows = np.array([pos[int(e)] for e in dev_ids])
print(f"final train: {len(dev_ids)} records / {dev['patient_id'].nunique()} patients; "
      f"folds={sorted(dev.strat_fold.unique())}")

manifest, t0 = [], time.time()

# ---------------- 传统模型
for task in ("MI", "CD"):
    y = dev[task].to_numpy().astype(int)
    for grp in ("A", "B", "A+B"):
        X = (A if grp == "A" else B if grp == "B" else pd.concat([A, B], axis=1)).loc[dev_ids]
        params = RULES["traditional"][grp]["params"]
        for seed in RULES["seeds"]:
            m = HistGradientBoostingClassifier(
                max_leaf_nodes=params["max_leaf_nodes"],
                learning_rate=params["learning_rate"],
                max_iter=params["max_iter"], early_stopping=False, random_state=int(seed))
            m.fit(X.to_numpy(float), y)
            p = m.predict_proba(X.to_numpy(float))[:, 1]
            thr = threshold_at_specificity(y, p, 0.90)
            import joblib
            path = P3 / "checkpoints" / f"{task}_{seed}_{grp.replace('+','')}_hgb.joblib"
            joblib.dump({"model": m, "params": params, "threshold": thr}, path)
            manifest.append({"task": task, "seed": int(seed), "model": f"{grp}-hgb",
                             "family": "traditional", "n_train": int(len(dev_ids)),
                             "threshold": float(thr), "sha256": sha256_file(path)})
            print(f"[{task} {grp} seed={seed}] thr={thr:.4f}", flush=True)

# ---------------- C-original（端到端）
for task in ("MI", "CD"):
    y = dev[task].to_numpy().astype(int)
    for arch in ("resnet", "tcn"):
        epochs = RULES["deep_c_original"]["train_epochs"][f"{task}|{arch}"]
        for seed in RULES["seeds"]:
            m, info = train_backbone_fixed(
                cache, rows, y, epochs=epochs - 1, arch=arch, model_cfg=exp["models"][arch],
                train_cfg=exp["train"], seed=int(seed), device="cuda", deterministic=DET[arch])
            p = predict_backbone(m, cache, rows, info["stats"])
            thr = threshold_at_specificity(y, p, 0.90)
            path = P3 / "checkpoints" / f"{task}_{seed}_Corig_{arch}.pt"
            torch.save({"state_dict": m.state_dict(), "arch": arch, "task": task,
                        "seed": int(seed), "epochs": int(epochs),
                        "norm_mean": info["stats"].mean, "norm_std": info["stats"].std,
                        "threshold": float(thr)}, path)
            manifest.append({"task": task, "seed": int(seed), "model": f"C-original-{arch}",
                             "family": "deep_c_original", "epochs": int(epochs),
                             "n_train": int(len(dev_ids)), "threshold": float(thr),
                             "sha256": sha256_file(path)})
            print(f"[{task} C-orig {arch} seed={seed}] epochs={epochs} thr={thr:.4f}", flush=True)
            del m
            torch.cuda.empty_cache()

# ---------------- 融合 backbone（C-only 与 C+A+B 共享）
for task in ("MI", "CD"):
    y = dev[task].to_numpy().astype(int)
    for arch in ("resnet", "tcn"):
        epochs = RULES["fusion"]["backbone_epochs"][f"{task}|{arch}"]
        for seed in RULES["seeds"]:
            m, info = train_backbone_fixed(
                cache, rows, y, epochs=epochs - 1, arch=arch, model_cfg=exp["models"][arch],
                train_cfg=exp["train"], seed=int(seed), device="cuda", deterministic=DET[arch])
            emb = embed_records(m, cache, rows, info["stats"])
            np.savez_compressed(P3 / "metrics" / f"emb_train_{task}_{seed}_{arch}.npz",
                                emb=emb, ecg_id=dev_ids.to_numpy())
            path = P3 / "checkpoints" / f"{task}_{seed}_fusion_bb_{arch}.pt"
            torch.save({"state_dict": m.state_dict(), "arch": arch, "task": task,
                        "seed": int(seed), "epochs": int(epochs),
                        "norm_mean": info["stats"].mean, "norm_std": info["stats"].std}, path)
            manifest.append({"task": task, "seed": int(seed), "model": f"fusion-backbone-{arch}",
                             "family": "fusion_backbone", "epochs": int(epochs),
                             "n_train": int(len(dev_ids)), "sha256": sha256_file(path)})
            print(f"[{task} fusion-bb {arch} seed={seed}] epochs={epochs}", flush=True)

# ---------------- 融合 head（C-only / C+A+B）
for task in ("MI", "CD"):
    y = dev[task].to_numpy().astype(int)
    for arch in ("resnet", "tcn"):
        for seed in RULES["seeds"]:
            z = np.load(P3 / "metrics" / f"emb_train_{task}_{seed}_{arch}.npz")
            emb, ids = z["emb"], z["ecg_id"]
            for grp in ("C-only", "C+A+B"):
                X, st = build_matrix(emb, ids, A, B, grp)
                epochs = RULES["fusion"]["head_epochs"][f"{task}|{arch}|{grp}"]
                h = fit_head_fixed(X, y, epochs=epochs - 1, seed=int(seed) + 7)
                p = predict_head(h, X)
                thr = threshold_at_specificity(y, p, 0.90)
                path = P3 / "checkpoints" / f"{task}_{seed}_{grp.replace('+','')}_{arch}_head.pt"
                pp = {}
                for k, v in st.items():
                    if k == "raw_median":
                        pp["raw_median"] = np.asarray(v)
                    else:
                        pp[k] = {"median": v.median_, "lo": v.lo_, "hi": v.hi_,
                                 "mean": v.mean_, "std": v.std_}
                torch.save({"state_dict": h.state_dict(), "group": grp, "epochs": int(epochs),
                            "threshold": float(thr), "preproc": pp}, path)
                manifest.append({"task": task, "seed": int(seed), "model": f"{grp}-{arch}",
                                 "family": "fusion", "epochs": int(epochs),
                                 "n_train": int(len(dev_ids)), "threshold": float(thr),
                                 "sha256": sha256_file(path)})
                print(f"[{task} {grp} {arch} seed={seed}] epochs={epochs} thr={thr:.4f}", flush=True)

pd.DataFrame(manifest).to_csv(P3 / "metrics" / "final_train_manifest.csv",
                              index=False, encoding="utf-8-sig")
dump_json({"n_records": int(len(dev_ids)), "n_patients": int(dev["patient_id"].nunique()),
           "folds": sorted(int(x) for x in dev.strat_fold.unique()),
           "elapsed_min": round((time.time() - t0) / 60, 1),
           "n_models": len(manifest), "fold10_used": False},
          P3 / "metrics" / "final_train_summary.json")
print(f"done {len(manifest)} models in {(time.time()-t0)/60:.1f} min")
