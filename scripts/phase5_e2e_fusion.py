# -*- coding: utf-8 -*-
"""Phase 5B: End-to-End Joint Fusion Control (ResNet1D E2E-C+A+B vs. E2E-C-only).

Addresses the reviewer question of whether freezing the deep backbone suppresses
potential gains from handcrafted (A) and spectral (B) features.
Both models share the exact same ResNet1D backbone, LayerNorm(256) on the pooled
waveform embedding, and 128-unit MLP classification head (Linear -> ReLU ->
Dropout(0.2) -> Linear), trained end-to-end jointly with identical splits,
optimizer, schedule, positive-class weighting, and seeds. They differ ONLY in
whether the training-fold standardized 62-d tabular vector [A_std | B_std | A_raw_mv]
is concatenated with LayerNorm(e) before the MLP head.

Supports resume-by-fold and both modes:
  --mode cv     : 5-fold patient-level CV on folds 1-8 (17,084 records)
  --mode fold10 : Train on folds 1-9 (19,230 records), evaluate once on fold 10 (2,198 records)
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import yaml  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

from src.dl.models import ResNet1D  # noqa: E402
from src.dl.train import NormStats, group_inner_split, lead_stats, set_seed  # noqa: E402
from src.dprime.core import RAW_MV, RAW_SCALE_MV  # noqa: E402
from src.ecgbase.config import dump_json, load_project_config  # noqa: E402
from src.evaluation.fast import METRICS, paired_bootstrap  # noqa: E402
from src.evaluation.metrics import format_p, threshold_at_specificity  # noqa: E402
from src.experiments.pipeline import Preprocessor  # noqa: E402


class E2EFusionResNet1D(nn.Module):
    """End-to-end ResNet1D with matched LayerNorm + 128-d MLP head.

    When tab_dim == 0, this is the strictly matched E2E-C-only control.
    When tab_dim > 0, standardized [A | B | A_raw_mv] is concatenated with
    LayerNorm(embed(x)) and trained end-to-end jointly.
    """

    def __init__(self, resnet_cfg: dict, tab_dim: int = 0, hidden: int = 128,
                 head_dropout: float = 0.2):
        super().__init__()
        self.backbone = ResNet1D(
            width=resnet_cfg["width"],
            blocks=tuple(resnet_cfg["blocks"]),
            kernel=resnet_cfg["kernel"],
            dropout=resnet_cfg["dropout"],
        )
        # Replace unused linear head in backbone to keep parameter accounting clean
        self.backbone.head = nn.Identity()
        emb_dim = resnet_cfg["width"] * 4  # 64 * 4 = 256
        self.emb_norm = nn.LayerNorm(emb_dim)
        self.tab_dim = int(tab_dim)
        in_dim = emb_dim + self.tab_dim
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(head_dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x_wave: torch.Tensor, x_tab: Optional[torch.Tensor] = None) -> torch.Tensor:
        e = self.emb_norm(self.backbone.embed(x_wave))
        if self.tab_dim > 0:
            assert x_tab is not None
            h = torch.cat([e, x_tab], dim=1)
        else:
            h = e
        return self.mlp(h).squeeze(-1)


class MultimodalECGDataset(Dataset):
    def __init__(self, signals: np.ndarray, rows: np.ndarray, y: np.ndarray,
                 stats: NormStats, tab: Optional[np.ndarray] = None):
        self.signals = signals
        self.rows = np.asarray(rows, dtype=np.int64)
        self.y = np.asarray(y, dtype=np.float32)
        self.mean = stats.mean.astype(np.float32)[:, None]
        self.std = stats.std.astype(np.float32)[:, None]
        self.tab = None if tab is None else np.asarray(tab, dtype=np.float32)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        x = np.asarray(self.signals[self.rows[i]], dtype=np.float32)
        x = (x - self.mean) / self.std
        if self.tab is not None:
            return torch.from_numpy(x), torch.from_numpy(self.tab[i]), torch.tensor(self.y[i])
        return torch.from_numpy(x), torch.empty(0, dtype=torch.float32), torch.tensor(self.y[i])


def fit_tabular_matrix(ids: np.ndarray, A: pd.DataFrame, B: pd.DataFrame,
                       pre: Optional[dict] = None) -> Tuple[np.ndarray, dict]:
    """Build leakage-free 62-d [A_std | B_std | A_raw_mv] matching src/dprime/core.py."""
    ids = np.asarray(ids)
    state = dict(pre or {})
    a = A.loc[ids].to_numpy(dtype=np.float64)
    if pre is None:
        pa = Preprocessor().fit(a)
        state["A"] = pa
    else:
        pa = state["A"]
    a_std = pa.transform(a)

    raw = A.loc[ids, RAW_MV].to_numpy(dtype=np.float64)
    if pre is None:
        med = np.nanmedian(raw, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        state["raw_median"] = med
    else:
        med = state["raw_median"]
    raw_block = np.where(np.isnan(raw), med, raw) / RAW_SCALE_MV

    b = B.loc[ids].to_numpy(dtype=np.float64)
    if pre is None:
        pb = Preprocessor().fit(b)
        state["B"] = pb
    else:
        pb = state["B"]
    b_std = pb.transform(b)

    X = np.concatenate([a_std, b_std, raw_block], axis=1).astype(np.float32)
    return X, state


@torch.no_grad()
def predict_e2e(model: nn.Module, loader: DataLoader, device: str = "cuda") -> np.ndarray:
    model.eval()
    out = []
    for xw, xt, _ in loader:
        xw = xw.to(device, non_blocking=True)
        xt_dev = xt.to(device, non_blocking=True) if model.tab_dim > 0 else None
        with torch.amp.autocast("cuda", enabled=(device == "cuda")):
            logits = model(xw, xt_dev)
        out.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(out) if out else np.array([])


def train_e2e_early_stop(
    signals: np.ndarray, tr_rows: np.ndarray, tr_y: np.ndarray, tr_tab: Optional[np.ndarray],
    va_rows: np.ndarray, va_y: np.ndarray, va_tab: Optional[np.ndarray],
    resnet_cfg: dict, train_cfg: dict, seed: int, device: str = "cuda",
) -> Tuple[nn.Module, Dict]:
    set_seed(seed)
    stats = lead_stats(signals, tr_rows)
    ds_tr = MultimodalECGDataset(signals, tr_rows, tr_y, stats, tr_tab)
    ds_va = MultimodalECGDataset(signals, va_rows, va_y, stats, va_tab)
    dl_tr = DataLoader(ds_tr, batch_size=train_cfg["batch_size"], shuffle=True,
                       num_workers=0, pin_memory=(device == "cuda"))
    dl_va = DataLoader(ds_va, batch_size=256, shuffle=False,
                       num_workers=0, pin_memory=(device == "cuda"))

    tab_dim = 0 if tr_tab is None else tr_tab.shape[1]
    model = E2EFusionResNet1D(resnet_cfg, tab_dim=tab_dim).to(device)
    n_pos = float(tr_y.sum())
    pos_weight = torch.tensor([(len(tr_y) - n_pos) / max(n_pos, 1.0)], device=device)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=train_cfg["lr"],
                            weight_decay=train_cfg["weight_decay"])
    max_ep = int(train_cfg["max_epochs"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_ep)
    scaler = torch.amp.GradScaler("cuda", enabled=bool(train_cfg.get("amp", True)))

    best = {"auroc": -np.inf, "epoch": -1, "state": None}
    patience = int(train_cfg["patience"])
    for ep in range(max_ep):
        model.train()
        for xw, xt, yb in dl_tr:
            xw = xw.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            xt_dev = xt.to(device, non_blocking=True) if tab_dim > 0 else None
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=bool(train_cfg.get("amp", True))):
                loss = crit(model(xw, xt_dev), yb)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        sched.step()

        p_va = predict_e2e(model, dl_va, device)
        auc = roc_auc_score(va_y, p_va) if len(np.unique(va_y)) > 1 else float("nan")
        if np.isfinite(auc) and auc > best["auroc"]:
            best = {"auroc": float(auc), "epoch": ep, "state": copy.deepcopy(model.state_dict())}
        elif ep - best["epoch"] >= patience:
            break
    if best["state"] is not None:
        model.load_state_dict(best["state"])
    return model, {"best_epoch": best["epoch"], "best_inner_auroc": best["auroc"], "stats": stats}


def train_e2e_fixed_epochs(
    signals: np.ndarray, tr_rows: np.ndarray, tr_y: np.ndarray, tr_tab: Optional[np.ndarray],
    epochs: int, resnet_cfg: dict, train_cfg: dict, seed: int, device: str = "cuda",
) -> Tuple[nn.Module, Dict]:
    set_seed(seed)
    stats = lead_stats(signals, tr_rows)
    ds_tr = MultimodalECGDataset(signals, tr_rows, tr_y, stats, tr_tab)
    dl_tr = DataLoader(ds_tr, batch_size=train_cfg["batch_size"], shuffle=True,
                       num_workers=0, pin_memory=(device == "cuda"))

    tab_dim = 0 if tr_tab is None else tr_tab.shape[1]
    model = E2EFusionResNet1D(resnet_cfg, tab_dim=tab_dim).to(device)
    n_pos = float(tr_y.sum())
    pos_weight = torch.tensor([(len(tr_y) - n_pos) / max(n_pos, 1.0)], device=device)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=train_cfg["lr"],
                            weight_decay=train_cfg["weight_decay"])
    n_ep = max(1, int(epochs))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_ep)
    scaler = torch.amp.GradScaler("cuda", enabled=bool(train_cfg.get("amp", True)))
    for _ in range(n_ep):
        model.train()
        for xw, xt, yb in dl_tr:
            xw = xw.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            xt_dev = xt.to(device, non_blocking=True) if tab_dim > 0 else None
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=bool(train_cfg.get("amp", True))):
                loss = crit(model(xw, xt_dev), yb)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        sched.step()
    return model, {"epochs": n_ep, "stats": stats}


def run_cv(args, cfg, exp, signals, pos, A, B, out_dir: Path, device: str):
    cache_dir = out_dir / "cv_folds"
    cache_dir.mkdir(parents=True, exist_ok=True)
    tasks = args.tasks or exp["labels"]
    seeds = args.seeds or exp["seeds"]
    fold_filter = args.folds
    groups_to_run = ["E2E-C-only", "E2E-C+A+B"]

    t_all = time.time()
    for task in tasks:
        for seed in seeds:
            folds = pd.read_csv(cfg.data_root / f"folds_{task}_seed{seed}.csv", index_col=0)
            y_all = folds[task].to_numpy().astype(int)
            rows = np.array([pos[int(e)] for e in folds.index])
            fr = folds["cv_fold"].to_numpy()
            ids_all = folds.index.to_numpy()
            pats_all = folds["patient_id"].to_numpy()

            for k in sorted(np.unique(fr)):
                if fold_filter is not None and int(k) not in fold_filter:
                    continue
                tr_o = np.where(fr != k)[0]
                va_o = np.where(fr == k)[0]
                assert len(set(pats_all[tr_o]) & set(pats_all[va_o])) == 0
                tr_i, va_i = group_inner_split(
                    pats_all[tr_o], y_all[tr_o],
                    exp["train"]["inner_val_frac"], int(seed) + 1000 + int(k))

                for grp in groups_to_run:
                    tag = f"{task}_{seed}_f{int(k)}_{grp.replace('+', '')}"
                    fold_file = cache_dir / f"{tag}.parquet"
                    meta_file = cache_dir / f"{tag}.json"
                    if fold_file.exists() and meta_file.exists():
                        continue

                    t0 = time.time()
                    use_tab = (grp == "E2E-C+A+B")
                    if use_tab:
                        tab_itr, st_in = fit_tabular_matrix(ids_all[tr_o][tr_i], A, B)
                        tab_iva, _ = fit_tabular_matrix(ids_all[tr_o][va_i], A, B, pre=st_in)
                    else:
                        tab_itr = tab_iva = None

                    model, info = train_e2e_early_stop(
                        signals,
                        rows[tr_o][tr_i], y_all[tr_o][tr_i], tab_itr,
                        rows[tr_o][va_i], y_all[tr_o][va_i], tab_iva,
                        exp["models"]["resnet"], exp["train"],
                        seed=int(seed) + int(k), device=device,
                    )

                    # Evaluate threshold on outer training fold (using inner-trained model & stats)
                    stats_tr = info["stats"]
                    if use_tab:
                        tab_tr_o, _ = fit_tabular_matrix(ids_all[tr_o], A, B, pre=st_in)
                        tab_va_o, _ = fit_tabular_matrix(ids_all[va_o], A, B, pre=st_in)
                    else:
                        tab_tr_o = tab_va_o = None

                    dl_tr_eval = DataLoader(
                        MultimodalECGDataset(signals, rows[tr_o], y_all[tr_o], stats_tr, tab_tr_o),
                        batch_size=256, shuffle=False, pin_memory=(device == "cuda"))
                    p_tr = predict_e2e(model, dl_tr_eval, device)
                    thr = threshold_at_specificity(y_all[tr_o], p_tr, 0.90)

                    dl_va_eval = DataLoader(
                        MultimodalECGDataset(signals, rows[va_o], y_all[va_o], stats_tr, tab_va_o),
                        batch_size=256, shuffle=False, pin_memory=(device == "cuda"))
                    p_va = predict_e2e(model, dl_va_eval, device)
                    auc = roc_auc_score(y_all[va_o], p_va)
                    dur = time.time() - t0

                    df_f = pd.DataFrame({
                        "task": task, "seed": int(seed), "fold": int(k), "group": grp,
                        "ecg_id": ids_all[va_o].astype(int),
                        "patient_id": pats_all[va_o].astype(int),
                        "y": y_all[va_o].astype(int),
                        "prob": p_va.astype(float),
                        "threshold": float(thr),
                    })
                    df_f.to_parquet(fold_file, index=False)
                    dump_json({
                        "task": task, "seed": int(seed), "fold": int(k), "group": grp,
                        "best_epoch": int(info["best_epoch"]),
                        "inner_auroc": float(info["best_inner_auroc"]),
                        "outer_auroc": float(auc),
                        "threshold": float(thr),
                        "seconds": round(dur, 1),
                    }, meta_file)
                    print(f"[E2E-CV {task} s={seed} f={k} {grp:10s}] "
                          f"outer={auc:.4f} ep={info['best_epoch']:2d} {dur:.1f}s", flush=True)
                    del model
                    torch.cuda.empty_cache()

    # Aggregate completed CV folds
    all_parquets = sorted(cache_dir.glob("*.parquet"))
    if not all_parquets:
        return
    pred = pd.concat([pd.read_parquet(p) for p in all_parquets], ignore_index=True)
    pred.to_csv(out_dir / "e2e_cv_oof_predictions.csv", index=False, encoding="utf-8-sig")

    metas = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(cache_dir.glob("*.json"))]
    pd.DataFrame(metas).to_csv(out_dir / "e2e_cv_run_log.csv", index=False, encoding="utf-8-sig")

    # Patient-level paired bootstrap matching analyze_dprime.py
    seed_rows, delta_rows = [], []
    for task in sorted(pred.task.unique()):
        for seed in sorted(pred.seed.unique()):
            sub = pred[(pred.task == task) & (pred.seed == seed)]
            if set(sub.group.unique()) != set(groups_to_run):
                continue
            piv = sub.pivot(index="ecg_id", columns="group", values="prob")
            thr = sub.pivot(index="ecg_id", columns="group", values="threshold")
            if piv.isna().any().any():
                continue
            ids = piv.index
            meta_id = sub.drop_duplicates("ecg_id").set_index("ecg_id").loc[ids]
            y = meta_id["y"].to_numpy().astype(int)
            g = meta_id["patient_id"].to_numpy()
            preds_d = {grp: piv[grp].to_numpy() for grp in groups_to_run}
            thrs_d = {grp: thr[grp].to_numpy() for grp in groups_to_run}
            point, boot = paired_bootstrap(y, preds_d, thrs_d, g, n_boot=1000,
                                           seed=20251019 + int(seed) % 1000)
            for grp in groups_to_run:
                spec_obs = float(((preds_d[grp] < thrs_d[grp]) & (y == 0)).sum() / (y == 0).sum())
                seed_rows.append({"task": task, "seed": int(seed), "group": grp,
                                  "n": int(len(y)), "n_pos": int(y.sum()),
                                  "observed_specificity": spec_obs, **point[grp]})
            for m in METRICS:
                a = np.asarray(boot["E2E-C-only"][m])
                c = np.asarray(boot["E2E-C+A+B"][m])
                n = min(len(a), len(c))
                dd = c[:n] - a[:n]
                pval = float(min(1.0, 2.0 * min((dd <= 0).mean(), (dd >= 0).mean())))
                delta_rows.append({
                    "task": task, "seed": int(seed),
                    "comparison": "E2E-C+A+B - E2E-C-only", "metric": m,
                    "delta": float(np.mean(dd)),
                    "ci_low": float(np.percentile(dd, 2.5)),
                    "ci_high": float(np.percentile(dd, 97.5)),
                    "p_value": pval, "n_boot": int(n),
                })

    if seed_rows:
        df_s = pd.DataFrame(seed_rows)
        df_d = pd.DataFrame(delta_rows)
        df_s.to_csv(out_dir / "e2e_cv_seed_summary.csv", index=False, encoding="utf-8-sig")
        df_d.to_csv(out_dir / "e2e_cv_deltas_raw.csv", index=False, encoding="utf-8-sig")
        agg = (df_s.groupby(["task", "group"], as_index=False)
               .agg(auroc_mean=("auroc", "mean"), auroc_sd=("auroc", "std"),
                    auprc_mean=("auprc", "mean"),
                    sens_mean=("sensitivity_at_90spec", "mean"),
                    spec_mean=("observed_specificity", "mean"),
                    brier_mean=("brier", "mean"), n_seeds=("seed", "count")))
        agg.to_csv(out_dir / "e2e_cv_aggregate.csv", index=False, encoding="utf-8-sig")

        ds = []
        for (task, comp), grp in df_d.groupby(["task", "comparison"]):
            row = {"task": task, "comparison": comp}
            for m in METRICS:
                s = grp[grp.metric == m]
                row[f"{m}_delta"] = float(s.delta.mean())
                row[f"{m}_ci_low"] = float(s.ci_low.min())
                row[f"{m}_ci_high"] = float(s.ci_high.max())
                row[f"{m}_p_max"] = float(s.p_value.max())
                row[f"{m}_p_str"] = format_p(float(s.p_value.max()), 1000)
            ds.append(row)
        df_ds = pd.DataFrame(ds)
        df_ds.to_csv(out_dir / "e2e_cv_delta_summary.csv", index=False, encoding="utf-8-sig")
        print("\n=== E2E CV AGGREGATE ===")
        print(agg.round(4).to_string(index=False))
        print("\n=== E2E CV DELTA SUMMARY ===")
        print(df_ds[["task", "comparison", "auroc_delta", "auroc_ci_low", "auroc_ci_high", "auroc_p_str"]].round(4).to_string(index=False))
    print(f"CV phase done in {(time.time()-t_all)/60:.1f} min")


def run_fold10(args, cfg, exp, signals, pos, A, B, out_dir: Path, device: str):
    """Train E2E-C-only and E2E-C+A+B on folds 1-9 (19,230 records), evaluate on fold 10."""
    f10_dir = out_dir / "fold10_runs"
    f10_dir.mkdir(parents=True, exist_ok=True)
    tasks = args.tasks or exp["labels"]
    seeds = args.seeds or exp["seeds"]
    groups_to_run = ["E2E-C-only", "E2E-C+A+B"]

    labels = pd.read_parquet(cfg.data_root / "labels.parquet")
    dev = labels[(labels["strat_fold"] <= 9) & (labels["has_diagnostic"] == 1)].copy()
    dev_ids = dev.index.to_numpy()
    dev_rows = np.array([pos[int(e)] for e in dev_ids])

    # Load fold 10 cached signals and features
    D10 = ROOT / "data" / "phase3_final_test"
    test = labels[labels["is_test10"] == 1].copy()
    test_ids = test.index.to_numpy()
    cache10 = np.load(D10 / "signals_fold10.npy")  # small (~270 MB), load to RAM
    rows10 = np.arange(len(test_ids))
    f10 = pd.read_parquet(D10 / "features_fold10.parquet")
    A10 = f10[list(A.columns)]
    B10 = f10[list(B.columns)]

    # Use median best epoch + 1 from CV run log if available; else fallback to frozen Phase 3 ResNet epochs (MI: 13, CD: 10)
    cv_log_path = out_dir / "e2e_cv_run_log.csv"
    ep_map = {("MI", "E2E-C-only"): 13, ("MI", "E2E-C+A+B"): 13,
              ("CD", "E2E-C-only"): 10, ("CD", "E2E-C+A+B"): 10}
    if cv_log_path.exists():
        cv_log = pd.read_csv(cv_log_path)
        for (t, g), sub in cv_log.groupby(["task", "group"]):
            ep_map[(t, g)] = int(round(sub["best_epoch"].median())) + 1
    print("Fold-10 training epochs:", ep_map)

    t_all = time.time()
    for task in tasks:
        y_dev = dev[task].to_numpy().astype(int)
        y_test = test[task].to_numpy().astype(int)
        for seed in seeds:
            for grp in groups_to_run:
                tag = f"f10_{task}_{seed}_{grp.replace('+', '')}"
                pf = f10_dir / f"{tag}.parquet"
                mf = f10_dir / f"{tag}.json"
                if pf.exists() and mf.exists():
                    continue
                t0 = time.time()
                use_tab = (grp == "E2E-C+A+B")
                if use_tab:
                    tab_dev, st_dev = fit_tabular_matrix(dev_ids, A, B)
                    tab_test, _ = fit_tabular_matrix(test_ids, A10, B10, pre=st_dev)
                else:
                    tab_dev = tab_test = None

                n_ep = ep_map[(task, grp)]
                model, info = train_e2e_fixed_epochs(
                    signals, dev_rows, y_dev, tab_dev,
                    epochs=n_ep, resnet_cfg=exp["models"]["resnet"],
                    train_cfg=exp["train"], seed=int(seed), device=device,
                )
                stats_dev = info["stats"]
                dl_dev = DataLoader(
                    MultimodalECGDataset(signals, dev_rows, y_dev, stats_dev, tab_dev),
                    batch_size=256, shuffle=False, pin_memory=(device == "cuda"))
                p_dev = predict_e2e(model, dl_dev, device)
                thr = threshold_at_specificity(y_dev, p_dev, 0.90)

                dl_test = DataLoader(
                    MultimodalECGDataset(cache10, rows10, y_test, stats_dev, tab_test),
                    batch_size=256, shuffle=False, pin_memory=(device == "cuda"))
                p_test = predict_e2e(model, dl_test, device)
                auc = roc_auc_score(y_test, p_test)
                dur = time.time() - t0

                pd.DataFrame({
                    "task": task, "seed": int(seed), "group": grp,
                    "ecg_id": test_ids.astype(int),
                    "patient_id": test["patient_id"].to_numpy().astype(int),
                    "y": y_test.astype(int),
                    "prob": p_test.astype(float),
                    "threshold": float(thr),
                }).to_parquet(pf, index=False)
                dump_json({
                    "task": task, "seed": int(seed), "group": grp,
                    "epochs": int(n_ep), "fold10_auroc": float(auc),
                    "threshold": float(thr), "seconds": round(dur, 1),
                }, mf)
                print(f"[E2E-F10 {task} s={seed} {grp:10s}] "
                      f"f10_auroc={auc:.4f} ep={n_ep:2d} {dur:.1f}s", flush=True)
                del model
                torch.cuda.empty_cache()

    # Aggregate seed-averaged predictions on fold 10 (matching Table 6 & Table 7)
    all_pf = sorted(f10_dir.glob("*.parquet"))
    if not all_pf:
        return
    pred = pd.concat([pd.read_parquet(p) for p in all_pf], ignore_index=True)
    pred.to_csv(out_dir / "e2e_fold10_predictions.csv", index=False, encoding="utf-8-sig")

    avg = (pred.groupby(["task", "group", "ecg_id", "patient_id", "y"], as_index=False)
           .agg(prob=("prob", "mean"), threshold=("threshold", "mean")))

    m_rows, d_rows = [], []
    for task in sorted(avg.task.unique()):
        sub = avg[avg.task == task]
        if set(sub.group.unique()) != set(groups_to_run):
            continue
        piv = sub.pivot(index="ecg_id", columns="group", values="prob")
        thr = sub.pivot(index="ecg_id", columns="group", values="threshold")
        ids = piv.index
        meta_id = sub.drop_duplicates("ecg_id").set_index("ecg_id").loc[ids]
        y = meta_id["y"].to_numpy().astype(int)
        g = meta_id["patient_id"].to_numpy()
        preds_d = {grp: piv[grp].to_numpy() for grp in groups_to_run}
        thrs_d = {grp: thr[grp].to_numpy() for grp in groups_to_run}
        point, boot = paired_bootstrap(y, preds_d, thrs_d, g, n_boot=1000, seed=20251019)
        for grp in groups_to_run:
            spec_obs = float(((preds_d[grp] < thrs_d[grp]) & (y == 0)).sum() / (y == 0).sum())
            m_rows.append({"task": task, "group": grp, "n": int(len(y)),
                           "observed_specificity": spec_obs, **point[grp]})
        for m in METRICS:
            a = np.asarray(boot["E2E-C-only"][m])
            c = np.asarray(boot["E2E-C+A+B"][m])
            n = min(len(a), len(c))
            dd = c[:n] - a[:n]
            pval = float(min(1.0, 2.0 * min((dd <= 0).mean(), (dd >= 0).mean())))
            d_rows.append({
                "task": task, "comparison": "E2E-C+A+B - E2E-C-only", "metric": m,
                "delta": float(point["E2E-C+A+B"][m] - point["E2E-C-only"][m]),
                "boot_mean": float(np.mean(dd)),
                "ci_low": float(np.percentile(dd, 2.5)),
                "ci_high": float(np.percentile(dd, 97.5)),
                "p_value": pval, "p_str": format_p(pval, 1000), "n_boot": int(n),
            })

    if m_rows:
        df_m = pd.DataFrame(m_rows)
        df_d = pd.DataFrame(d_rows)
        df_m.to_csv(out_dir / "e2e_fold10_metrics.csv", index=False, encoding="utf-8-sig")
        df_d.to_csv(out_dir / "e2e_fold10_deltas.csv", index=False, encoding="utf-8-sig")
        print("\n=== E2E FOLD-10 METRICS (seed-averaged) ===")
        print(df_m.round(4).to_string(index=False))
        print("\n=== E2E FOLD-10 DELTAS ===")
        print(df_d[df_d.metric == "auroc"][["task", "comparison", "delta", "ci_low", "ci_high", "p_str"]].round(4).to_string(index=False))
    print(f"Fold-10 phase done in {(time.time()-t_all)/60:.1f} min")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["cv", "fold10", "both"], default="both")
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--folds", nargs="*", type=int, default=None)
    args = ap.parse_args()

    cfg = load_project_config()
    exp = yaml.safe_load((ROOT / "configs" / "phase2.yaml").read_text(encoding="utf-8"))
    out_dir = ROOT / "outputs" / "phase5_supplementary" / "e2e_fusion"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("Loading dl_signals.npy into RAM...", flush=True)
    t_load = time.time()
    signals = np.load(cfg.data_root / "dl_signals.npy")  # ~2.35 GB into RAM for fast GPU feeding
    print(f"Loaded signals {signals.shape} in {time.time()-t_load:.1f}s", flush=True)

    idx_df = pd.read_parquet(cfg.data_root / "dl_index.parquet")
    pos = {int(e): i for i, e in enumerate(idx_df.ecg_id)}
    A = pd.read_parquet(cfg.data_root / "features_A.parquet")
    B = pd.read_parquet(cfg.data_root / "features_B.parquet")

    if args.mode in ("cv", "both"):
        run_cv(args, cfg, exp, signals, pos, A, B, out_dir, device)
    if args.mode in ("fold10", "both"):
        run_fold10(args, cfg, exp, signals, pos, A, B, out_dir, device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
