# -*- coding: utf-8 -*-
"""Phase 3：fold 10 一次性最终测试（在所有模型训练并保存之后运行）。

纪律：本脚本只在模型与阈值全部落盘后运行；预测与真实标签同时保存；不调参、不重跑。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from src.dl.models import build_model  # noqa: E402
from src.dl.train import NormStats  # noqa: E402
from src.dprime.core import (build_matrix, embed_records, predict_backbone,  # noqa: E402
                             predict_head)
from src.ecgbase.config import dump_json, load_project_config  # noqa: E402
from src.ecgbase.io import read_ptbxl_record  # noqa: E402
from src.ecgbase.preprocess import bandpass, resample_to_target  # noqa: E402
from src.experiments.pipeline import Preprocessor  # noqa: E402
from src.features.extract import extract_one  # noqa: E402

cfg = load_project_config()
exp = yaml.safe_load((ROOT / "configs" / "phase2.yaml").read_text(encoding="utf-8"))
P3 = ROOT / "outputs" / "phase3_final_test"
D10 = ROOT / "data" / "phase3_final_test"
D10.mkdir(parents=True, exist_ok=True)

frozen = json.loads((P3 / "metrics" / "frozen_protocol.json").read_text(encoding="utf-8"))
manifest = pd.read_csv(P3 / "metrics" / "final_train_manifest.csv")
assert len(manifest) >= 24, f"模型数量不足: {len(manifest)}"
print(f"frozen at {frozen['frozen_at']}; trained models: {len(manifest)}")

labels = pd.read_parquet(cfg.data_root / "labels.parquet")
test = labels[labels["is_test10"] == 1].copy()
test_ids = test.index
print(f"fold10: {len(test_ids)} records / {test['patient_id'].nunique()} patients")
meta = pd.read_csv(cfg.ptbxl_root / "ptbxl_database.csv", index_col="ecg_id")

# ---------- 特征（A/B）与信号缓存
feat_path = D10 / "features_fold10.parquet"
if feat_path.exists():
    f10 = pd.read_parquet(feat_path)
else:
    t0 = time.time()
    rows = [extract_one(int(e), meta.loc[e, "filename_hr"], int(labels.loc[e, "patient_id"]))
            for e in test_ids]
    f10 = pd.DataFrame(rows).set_index("ecg_id")
    f10.to_parquet(feat_path)
    print(f"features extracted in {time.time()-t0:.1f}s")

sig_path = D10 / "signals_fold10.npy"
if not sig_path.exists():
    arr = np.lib.format.open_memmap(sig_path, mode="w+", dtype=np.float32,
                                    shape=(len(test_ids), 12, 2500))
    for i, e in enumerate(test_ids):
        rec = read_ptbxl_record(cfg.ptbxl_root / (meta.loc[e, "filename_hr"] + ".hea"))
        sig = bandpass(resample_to_target(rec.signal, rec.fs, 250), 250, 0.5, 40.0)
        arr[i] = np.ascontiguousarray(sig.T)
    arr.flush()
    del arr
    print("signals cached")
cache10 = np.load(sig_path, mmap_mode="r")
assert cache10.shape[0] == len(test_ids)

A10 = f10[[c for c in pd.read_parquet(cfg.data_root / "features_A.parquet").columns]]
B10 = f10[[c for c in pd.read_parquet(cfg.data_root / "features_B.parquet").columns]]
rows10 = np.arange(len(test_ids))

pred_rows = []
t0 = time.time()
for task in ("MI", "CD"):
    y = test[task].to_numpy().astype(int)
    # 传统
    for grp in ("A", "B", "A+B"):
        X = (A10 if grp == "A" else B10 if grp == "B" else pd.concat([A10, B10], axis=1))
        for seed in (20251019, 20251020, 20251021):
            path = P3 / "checkpoints" / f"{task}_{seed}_{grp.replace('+','')}_hgb.joblib"
            bundle = joblib.load(path)
            p = bundle["model"].predict_proba(X.to_numpy(float))[:, 1]
            for eid, pp in zip(test_ids, p):
                pred_rows.append({"task": task, "seed": int(seed), "model": f"{grp}-hgb",
                                  "family": "traditional", "ecg_id": int(eid),
                                  "patient_id": int(labels.loc[eid, "patient_id"]),
                                  "y": int(labels.loc[eid, task]), "prob": float(pp),
                                  "threshold": float(bundle["threshold"])})
    # 深度 C-original
    for arch in ("resnet", "tcn"):
        for seed in (20251019, 20251020, 20251021):
            path = P3 / "checkpoints" / f"{task}_{seed}_Corig_{arch}.pt"
            ck = torch.load(path, map_location="cuda", weights_only=False)
            m = build_model(arch, exp["models"][arch]).cuda()
            m.load_state_dict(ck["state_dict"])
            st = NormStats(mean=ck["norm_mean"], std=ck["norm_std"])
            p = predict_backbone(m, cache10, rows10, st)
            for eid, pp in zip(test_ids, p):
                pred_rows.append({"task": task, "seed": int(seed), "model": f"C-original-{arch}",
                                  "family": "deep_c_original", "ecg_id": int(eid),
                                  "patient_id": int(labels.loc[eid, "patient_id"]),
                                  "y": int(labels.loc[eid, task]), "prob": float(pp),
                                  "threshold": float(ck["threshold"])})
            del m
            torch.cuda.empty_cache()
    # 融合
    for arch in ("resnet", "tcn"):
        for seed in (20251019, 20251020, 20251021):
            bb = torch.load(P3 / "checkpoints" / f"{task}_{seed}_fusion_bb_{arch}.pt",
                            map_location="cuda", weights_only=False)
            m = build_model(arch, exp["models"][arch]).cuda()
            m.load_state_dict(bb["state_dict"])
            st = NormStats(mean=bb["norm_mean"], std=bb["norm_std"])
            emb = embed_records(m, cache10, rows10, st)
            for grp in ("C-only", "C+A+B"):
                ck = torch.load(P3 / "checkpoints" /
                                f"{task}_{seed}_{grp.replace('+','')}_{arch}_head.pt",
                                map_location="cuda", weights_only=False)
                pre = {}
                for k, v in ck["preproc"].items():
                    if k == "raw_median":
                        pre[k] = np.asarray(v)
                    else:
                        pre[k] = Preprocessor(median_=np.asarray(v["median"]),
                                              lo_=np.asarray(v["lo"]), hi_=np.asarray(v["hi"]),
                                              mean_=np.asarray(v["mean"]), std_=np.asarray(v["std"]))
                X, _ = build_matrix(emb, test_ids.to_numpy(), A10, B10, grp, pre=pre)
                from src.dprime.core import FusionHead
                head = FusionHead(X.shape[1]).cuda()
                head.load_state_dict(ck["state_dict"])
                p = predict_head(head, X)
                for eid, pp in zip(test_ids, p):
                    pred_rows.append({"task": task, "seed": int(seed), "model": f"{grp}-{arch}",
                                      "family": "fusion", "ecg_id": int(eid),
                                      "patient_id": int(labels.loc[eid, "patient_id"]),
                                      "y": int(labels.loc[eid, task]), "prob": float(pp),
                                      "threshold": float(ck["threshold"])})
            del m
            torch.cuda.empty_cache()

pred = pd.DataFrame(pred_rows)
pred.to_csv(P3 / "predictions" / "fold10_predictions.csv", index=False, encoding="utf-8-sig")
dump_json({"n_records": int(len(test_ids)), "n_patients": int(test["patient_id"].nunique()),
           "n_predictions": int(len(pred)), "models": sorted(pred.model.unique().tolist()),
           "elapsed_min": round((time.time() - t0) / 60, 1),
           "fold10_read_ids": [int(x) for x in test_ids]},
          P3 / "metrics" / "fold10_prediction_manifest.json")
print(f"done {len(pred)} predictions in {(time.time()-t0)/60:.1f} min")
