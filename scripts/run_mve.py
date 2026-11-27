# -*- coding: utf-8 -*-
"""阶段 7：MI / CD 两任务的 Baseline、A、B、A+B 交叉验证实验。

- 5 折患者分组 CV × 3 seeds × 4 特征组 × 2 模型
- 内层 3 折选超参（预算固定 4 组）
- 早停/阈值/标准化全部只用训练折
- fold 10 完全不参与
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

from src.ecgbase.config import (dump_json, load_experiment_config,  # noqa: E402
                                load_project_config, sha256_file, sha256_tree)
from src.evaluation.metrics import binary_metrics, threshold_at_specificity  # noqa: E402
from src.experiments.pipeline import (Preprocessor, inner_select, make_model,  # noqa: E402
                                      param_grid)


def build_groups(labels: pd.DataFrame, fa: pd.DataFrame, fb: pd.DataFrame) -> dict:
    base = pd.DataFrame({
        "age": labels["age"].where(labels["age"] <= 100),
        "sex": labels["sex"].astype(float),
    }, index=labels.index)
    return {
        "baseline": base,
        "A": fa,
        "B": fb,
        "A+B": pd.concat([fa, fb], axis=1),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--reuse-params", action="store_true",
                    help="复用 run_manifest.json 中已选超参（仅重算阈值/预测时使用）")
    args = ap.parse_args()

    cfg = load_project_config()
    exp = load_experiment_config()
    labels = pd.read_parquet(cfg.data_root / "labels.parquet")
    fa = pd.read_parquet(cfg.data_root / "features_A.parquet")
    fb = pd.read_parquet(cfg.data_root / "features_B.parquet")
    meta = pd.read_parquet(cfg.data_root / "feature_meta.parquet")

    tasks = args.tasks or exp["labels"]
    models = args.models or ["logreg", "hgb"]
    seeds = args.seeds or exp["evaluation"]["seeds"]
    groups = build_groups(labels, fa, fb)
    target_spec = exp["evaluation"]["target_specificity"]

    pred_rows, metric_rows, run_rows = [], [], []
    reused = {}
    if args.reuse_params:
        old = json.loads((cfg.output_root / "metrics" / "run_manifest.json").read_text(encoding="utf-8"))
        for r in old["runs"]:
            reused[(r["task"], int(r["seed"]), r["group"], r["model"])] = r["chosen_params"]
        print(f"reuse-params: {len(reused)} runs from previous manifest")
    t_all = time.time()
    for task in tasks:
        for seed in seeds:
            fold_df = pd.read_csv(cfg.data_root / f"folds_{task}_seed{seed}.csv", index_col=0)
            ids = fold_df.index
            y_all = fold_df[task].to_numpy().astype(int)
            for group in exp["groups"]:
                Xall = groups[group].loc[ids].to_numpy(dtype=np.float64)
                for model_name in models:
                    grid = param_grid(model_name, exp["models"][model_name])
                    probs = np.full(len(ids), np.nan)
                    thr_arr = np.full(len(ids), np.nan)
                    chosen = []
                    reuse_key = (task, int(seed), group, model_name)
                    reuse_list = reused.get(reuse_key)
                    for pos, k in enumerate(sorted(fold_df["cv_fold"].unique())):
                        tr = np.where(fold_df["cv_fold"].to_numpy() != k)[0]
                        va = np.where(fold_df["cv_fold"].to_numpy() == k)[0]
                        Xtr, Xva = Xall[tr], Xall[va]
                        ytr, yva = y_all[tr], y_all[va]
                        gtr = fold_df["patient_id"].to_numpy()[tr]
                        if reuse_list is not None and pos < len(reuse_list):
                            params = reuse_list[pos]
                        else:
                            params = inner_select(Xtr, ytr, gtr, model_name, grid,
                                                  n_splits=exp["data"]["inner_cv_folds"],
                                                  seed=seed + 1)
                        pp = Preprocessor().fit(Xtr)
                        m = make_model(model_name, params, seed)
                        m.fit(pp.transform(Xtr), ytr)
                        p_tr = m.predict_proba(pp.transform(Xtr))[:, 1]
                        p_va = m.predict_proba(pp.transform(Xva))[:, 1]
                        thr = threshold_at_specificity(ytr, p_tr, target_spec)
                        probs[va] = p_va
                        thr_arr[va] = thr
                        chosen.append(params)
                        mm = binary_metrics(yva, p_va, thr)
                        metric_rows.append({"task": task, "seed": seed, "group": group,
                                            "model": model_name, "fold": int(k),
                                            "n": int(len(va)), "n_pos": int(yva.sum()),
                                            **mm})
                    if np.isnan(probs).any():
                        raise AssertionError("存在未预测样本")
                    for i, eid in enumerate(ids):
                        pred_rows.append({"task": task, "seed": seed, "group": group,
                                          "model": model_name, "ecg_id": int(eid),
                                          "patient_id": int(fold_df.loc[eid, "patient_id"]),
                                          "y": int(y_all[i]), "prob": float(probs[i]),
                                          "threshold": float(thr_arr[i])})
                    run_rows.append({"task": task, "seed": seed, "group": group,
                                     "model": model_name, "chosen_params": chosen,
                                     "n": int(len(ids))})
                    print(f"[{task} seed={seed} {group:8s} {model_name:6s}] "
                          f"auroc={binary_metrics(y_all, probs, thr_arr)['auroc']:.4f} "
                          f"auprc={binary_metrics(y_all, probs, thr_arr)['auprc']:.4f}",
                          flush=True)

    out = cfg.output_root
    for sub in ("predictions", "metrics", "models", "logs"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    pd.DataFrame(pred_rows).to_csv(out / "predictions" / "oof_predictions.csv",
                                   index=False, encoding="utf-8-sig")
    pd.DataFrame(metric_rows).to_csv(out / "metrics" / "fold_metrics.csv",
                                     index=False, encoding="utf-8-sig")
    dump_json({"runs": run_rows, "elapsed_min": round((time.time() - t_all) / 60, 2)},
              out / "metrics" / "run_manifest.json")

    manifest = {
        "config_phase1_sha256": sha256_file(ROOT / "configs" / "phase1_mve.yaml"),
        "config_project_sha256": sha256_file(ROOT / "configs" / "project.yaml"),
        "code_sha256": sha256_tree(ROOT / "src"),
        "tasks": tasks, "models": models, "seeds": seeds, "groups": exp["groups"],
        "target_specificity": target_spec,
        "elapsed_min": round((time.time() - t_all) / 60, 2),
        "fold10_used": False,
        "georgia_used": False,
    }
    dump_json(manifest, out / "metrics" / "experiment_manifest.json")
    print(f"done in {manifest['elapsed_min']} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
