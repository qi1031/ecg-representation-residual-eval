# -*- coding: utf-8 -*-
"""D′ 阶段 1：为每个外层折训练 backbone-a / backbone-b 并导出 embedding。

- backbone-a：内层训练集，内层验证早停；embedding 用于 head 选择
- backbone-b：完整外层训练集，固定轮数 = backbone-a 的 best_epoch；embedding 用于最终 head
- 每个 backbone 保存 checkpoint + 归一化统计量；embedding 保存为 npz（含 ecg_id）
- 可断点续跑：已存在的 checkpoint/npz 跳过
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

from src.dl.train import group_inner_split  # noqa: E402
from src.dprime.core import (embed_records, sha256_file, train_backbone,  # noqa: E402
                             train_backbone_fixed)
from src.ecgbase.config import dump_json, load_project_config  # noqa: E402

cfg = load_project_config()
exp = yaml.safe_load((ROOT / "configs" / "phase2.yaml").read_text(encoding="utf-8"))
OUT = ROOT / "outputs" / "phase2_dprime"
CKPT = OUT / "checkpoints"
EMB = OUT / "embeddings"
META = OUT / "metrics"
for d in (CKPT, EMB, META):
    d.mkdir(parents=True, exist_ok=True)

DETERMINISTIC = {"resnet": True, "tcn": False}   # 预注册：TCN 确定性慢 36×，单独声明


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

    cache = np.load(cfg.data_root / "dl_signals.npy", mmap_mode="r")
    idx_df = pd.read_parquet(cfg.data_root / "dl_index.parquet")
    pos = {int(e): i for i, e in enumerate(idx_df.ecg_id)}
    labels = pd.read_parquet(cfg.data_root / "labels.parquet")
    fold9 = set(labels.index[labels.is_val9 == 1])
    fold10 = set(labels.index[labels.is_test10 == 1])

    manifest, t_all = [], time.time()
    for task in tasks:
        for seed in seeds:
            folds = pd.read_csv(cfg.data_root / f"folds_{task}_seed{seed}.csv", index_col=0)
            y = folds[task].to_numpy().astype(int)
            g = folds["patient_id"].to_numpy()
            rows = np.array([pos[int(e)] for e in folds.index])
            fr = folds["cv_fold"].to_numpy()
            assert not (set(folds.index) & fold10), "fold 10 进入 folds"
            assert not (set(folds.index) & fold9), "fold 9 进入 folds"
            for k in sorted(np.unique(fr)):
                if fold_filter and int(k) not in fold_filter:
                    continue
                tr = np.where(fr != k)[0]
                va = np.where(fr == k)[0]
                assert len(set(g[tr]) & set(g[va])) == 0
                tr_i, va_i = group_inner_split(g[tr], y[tr], exp["train"]["inner_val_frac"],
                                               int(seed) + 1000 + int(k))
                for arch in archs:
                    tag = f"{task}_{seed}_{int(k)}_{arch}"
                    ck_a = CKPT / f"{tag}_a.pt"
                    ck_b = CKPT / f"{tag}_b.pt"
                    npz_a = EMB / f"{tag}_a.npz"
                    npz_b = EMB / f"{tag}_b.npz"
                    det = DETERMINISTIC[arch]
                    cfg_a = exp["models"][arch]

                    if ck_a.exists() and npz_a.exists() and ck_b.exists() and npz_b.exists():
                        manifest.append({"task": task, "seed": int(seed), "fold": int(k),
                                         "arch": arch, "stage": "cached",
                                         "best_epoch": -1,
                                         "n_inner_tr": int(len(tr_i)), "n_inner_va": int(len(va_i)),
                                         "n_tr": int(len(tr)), "n_va": int(len(va)),
                                         "deterministic": det, "status": "cached"})
                        continue

                    t0 = time.time()
                    model_a, info_a = train_backbone(
                        cache, rows[tr][tr_i], y[tr][tr_i], rows[tr][va_i], y[tr][va_i],
                        arch, cfg_a, exp["train"], seed=int(seed) + int(k),
                        device="cuda", deterministic=det)
                    torch.save({"state_dict": model_a.state_dict(), "arch": arch,
                                "task": task, "seed": int(seed), "fold": int(k),
                                "stage": "a", "best_epoch": info_a["best_epoch"],
                                "norm_mean": info_a["stats"].mean,
                                "norm_std": info_a["stats"].std}, ck_a)
                    (CKPT / f"{tag}_a.json").write_text(json.dumps(
                        {"best_epoch": info_a["best_epoch"],
                         "inner_auroc": info_a["best_inner_auroc"]}, ensure_ascii=False),
                        encoding="utf-8")
                    e_it = embed_records(model_a, cache, rows[tr][tr_i], info_a["stats"])
                    e_iv = embed_records(model_a, cache, rows[tr][va_i], info_a["stats"])
                    np.savez_compressed(npz_a, inner_tr_emb=e_it, inner_va_emb=e_iv,
                                        inner_tr_idx=folds.index[tr][tr_i].to_numpy(),
                                        inner_va_idx=folds.index[tr][va_i].to_numpy())
                    del model_a
                    torch.cuda.empty_cache()

                    model_b, info_b = train_backbone_fixed(
                        cache, rows[tr], y[tr], epochs=max(info_a["best_epoch"], 0),
                        arch=arch, model_cfg=cfg_a, train_cfg=exp["train"],
                        seed=int(seed) + int(k), device="cuda", deterministic=det)
                    torch.save({"state_dict": model_b.state_dict(), "arch": arch,
                                "task": task, "seed": int(seed), "fold": int(k),
                                "stage": "b", "epochs": info_b["epochs"],
                                "norm_mean": info_b["stats"].mean,
                                "norm_std": info_b["stats"].std}, ck_b)
                    e_tr = embed_records(model_b, cache, rows[tr], info_b["stats"])
                    e_va = embed_records(model_b, cache, rows[va], info_b["stats"])
                    np.savez_compressed(npz_b, tr_emb=e_tr, va_emb=e_va,
                                        tr_idx=folds.index[tr].to_numpy(),
                                        va_idx=folds.index[va].to_numpy())
                    del model_b
                    torch.cuda.empty_cache()

                    manifest.append({"task": task, "seed": int(seed), "fold": int(k),
                                     "arch": arch, "stage": "a+b",
                                     "best_epoch": int(info_a["best_epoch"]),
                                     "inner_auroc": info_a["best_inner_auroc"],
                                     "n_inner_tr": int(len(tr_i)), "n_inner_va": int(len(va_i)),
                                     "n_tr": int(len(tr)), "n_va": int(len(va)),
                                     "deterministic": det,
                                     "seconds": round(time.time() - t0, 1),
                                     "ckpt_a_sha256": sha256_file(ck_a),
                                     "ckpt_b_sha256": sha256_file(ck_b)})
                    print(f"[{task} s={seed} f={k} {arch}] a_ep={info_a['best_epoch']} "
                          f"b_ep={info_b['epochs']} {time.time()-t0:.0f}s", flush=True)

    pd.DataFrame(manifest).to_csv(META / "embedding_manifest.csv", index=False, encoding="utf-8-sig")
    dump_json({"runs": len(manifest), "elapsed_min": round((time.time() - t_all) / 60, 1),
               "deterministic": DETERMINISTIC}, META / "embedding_build_manifest.json")
    print(f"done {len(manifest)} entries in {(time.time()-t_all)/60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
