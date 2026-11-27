# -*- coding: utf-8 -*-
"""Phase 4.5B：冻结模型 Georgia CD 一次性推理。"""
from __future__ import annotations

import hashlib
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

from src.dprime.core import FusionHead, build_matrix  # noqa: E402
from src.dl.models import build_model  # noqa: E402
from src.experiments.pipeline import Preprocessor  # noqa: E402

OUT = ROOT / "outputs/phase4_5_georgia_cd"
PRE = OUT / "preprocessed"
CK = ROOT / "outputs/phase3_final_test/checkpoints"
SEEDS = (20251019, 20251020, 20251021)
BATCH = 256
DEV = "cuda" if torch.cuda.is_available() else "cpu"
MODELS = [
    ("A-HGB", "A-hgb", "hgb", "A", None),
    ("B-HGB", "B-hgb", "hgb", "B", None),
    ("A+B-HGB", "A+B-hgb", "hgb", "A+B", None),
    ("C-original-ResNet1D", "C-original-resnet", "orig", "C", "resnet"),
    ("C-original-TCN", "C-original-tcn", "orig", "C", "tcn"),
    ("C-only-ResNet1D", "C-only-resnet", "fusion", "C-only", "resnet"),
    ("C-only-TCN", "C-only-tcn", "fusion", "C-only", "tcn"),
    ("C+A+B-ResNet1D", "C+A+B-resnet", "fusion", "C+A+B", "resnet"),
    ("C+A+B-TCN", "C+A+B-tcn", "fusion", "C+A+B", "tcn"),
]


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def load_pp(hk: dict) -> dict:
    """把 Phase 3 保存的 preproc 统计量还原为 Preprocessor 对象。"""
    pre = {}
    for k in ("A", "B"):
        d = hk["preproc"][k]
        p = Preprocessor()
        p.median_ = np.asarray(d["median"], dtype=np.float64)
        p.lo_ = np.asarray(d["lo"], dtype=np.float64)
        p.hi_ = np.asarray(d["hi"], dtype=np.float64)
        p.mean_ = np.asarray(d["mean"], dtype=np.float64)
        p.std_ = np.asarray(d["std"], dtype=np.float64)
        pre[k] = p
    pre["raw_median"] = np.asarray(hk["preproc"]["raw_median"], dtype=np.float64)
    return pre
def norm_signal(sig: np.ndarray, mean, std) -> np.ndarray:
    m = np.asarray(mean, dtype=np.float32).reshape(1, 12, 1)
    s = np.asarray(std, dtype=np.float32).reshape(1, 12, 1)
    return (sig - m) / s


@torch.no_grad()
def deep_predict(model, sig: np.ndarray, mean, std, mode: str = "forward") -> np.ndarray:
    model.eval()
    out = []
    for a in range(0, len(sig), BATCH):
        xb = torch.from_numpy(norm_signal(np.asarray(sig[a:a + BATCH]), mean, std)).to(DEV)
        if mode == "embed":
            out.append(model.embed(xb).float().cpu().numpy())
        else:
            out.append(torch.sigmoid(model(xb).float()).cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def head_predict(model, X: np.ndarray) -> np.ndarray:
    model.eval()
    out = []
    for a in range(0, len(X), 2048):
        xb = torch.from_numpy(np.asarray(X[a:a + 2048], dtype=np.float32)).to(DEV)
        out.append(torch.sigmoid(model(xb)).cpu().numpy())
    return np.concatenate(out)


def main() -> int:
    t0 = time.time()
    lst = pd.read_csv(OUT / "manifests/final_test_list.csv", encoding="utf-8-sig")
    ids = lst.record_id.astype(str).to_numpy()
    y = lst.CD_label.to_numpy().astype(int)
    sig = np.load(PRE / "georgia_dl_signals.npy", mmap_mode="r")
    assert sig.shape == (7464, 12, 2500)
    A = pd.read_parquet(PRE / "features_A_georgia.parquet")
    B = pd.read_parquet(PRE / "features_B_georgia.parquet")
    A.index = ids
    B.index = ids
    exp = yaml.safe_load((ROOT / "configs/phase2.yaml").read_text(encoding="utf-8"))
    pred_rows = []
    inv = []

    for seed in SEEDS:
        emb = {}
        for arch in ("resnet", "tcn"):
            cp = CK / f"CD_{seed}_fusion_bb_{arch}.pt"
            ck = torch.load(cp, map_location="cpu", weights_only=False)
            model = build_model(arch, exp["models"][arch]).to(DEV)
            model.load_state_dict(ck["state_dict"])
            emb[arch] = deep_predict(model, sig, ck["norm_mean"], ck["norm_std"], "embed")
            inv.append({"model": f"fusion-backbone-{arch}", "seed": seed, "file": cp.name,
                        "sha256": sha(cp), "threshold": None,
                        "norm_mean": np.asarray(ck["norm_mean"]).tolist(),
                        "norm_std": np.asarray(ck["norm_std"]).tolist()})
            print(f"[embed {arch} {seed}] {emb[arch].shape} {time.time()-t0:.1f}s", flush=True)

        for name, key, kind, group, arch in MODELS:
            if kind == "hgb":
                suffix = {"A": "A", "B": "B", "A+B": "AB"}[group]
                cp = CK / f"CD_{seed}_{suffix}_hgb.joblib"
                obj = joblib.load(cp)
                X = (A if group == "A" else B if group == "B" else pd.concat([A, B], axis=1))
                p = obj["model"].predict_proba(X.to_numpy(float))[:, 1]
                thr = float(obj["threshold"])
                h = sha(cp)
            elif kind == "orig":
                cp = CK / f"CD_{seed}_Corig_{arch}.pt"
                ck = torch.load(cp, map_location="cpu", weights_only=False)
                model = build_model(arch, exp["models"][arch]).to(DEV)
                model.load_state_dict(ck["state_dict"])
                p = deep_predict(model, sig, ck["norm_mean"], ck["norm_std"])
                thr = float(ck["threshold"])
                h = sha(cp)
                inv.append({"model": name, "seed": seed, "file": cp.name, "sha256": h,
                            "threshold": thr,
                            "norm_mean": np.asarray(ck["norm_mean"]).tolist(),
                            "norm_std": np.asarray(ck["norm_std"]).tolist()})
            else:
                group_tag = "C-only" if group == "C-only" else "CAB"
                hp = CK / f"CD_{seed}_{group_tag}_{arch}_head.pt"
                hk = torch.load(hp, map_location="cpu", weights_only=False)
                pre = load_pp(hk) if group == "C+A+B" else {}
                X, _ = build_matrix(emb[arch], ids, A, B, group, pre=pre)
                in_dim = int(hk["state_dict"]["net.0.weight"].shape[1])
                if X.shape[1] != in_dim:
                    raise AssertionError(f"head input dim {name} {X.shape[1]} vs {in_dim}")
                head = FusionHead(in_dim).to(DEV)
                head.load_state_dict(hk["state_dict"])
                p = head_predict(head, X)
                thr = float(hk["threshold"])
                cp = hp
                h = sha(cp)
                inv.append({"model": name, "seed": seed, "file": cp.name, "sha256": h,
                            "threshold": thr, "head_in_dim": in_dim,
                            "preproc_present": bool(pre)})
            if p.shape != (7464,) or not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
                raise AssertionError(f"bad predictions {name} {seed}: {p.shape}")
            for i in range(7464):
                pred_rows.append({"record_id": ids[i], "true_label": int(y[i]),
                                  "model_name": name, "model_key": key,
                                  "architecture": arch or "HGB", "feature_group": group,
                                  "seed": seed, "predicted_probability": float(p[i]),
                                  "frozen_threshold": thr,
                                  "binary_prediction": int(p[i] >= thr),
                                  "preprocessing_valid": True,
                                  "checkpoint_sha256": h})
            print(f"[pred {name} {seed}] min={p.min():.4f} max={p.max():.4f} "
                  f"thr={thr:.4f} {time.time()-t0:.1f}s", flush=True)
    pred = pd.DataFrame(pred_rows)
    pred.to_csv(OUT / "predictions/georgia_cd_predictions_long.csv", index=False,
                encoding="utf-8-sig")
    pred.to_parquet(OUT / "predictions/georgia_cd_predictions_long.parquet", index=False)
    wide = pred.pivot_table(index=["record_id", "true_label"],
                            columns=["model_name", "seed"],
                            values="predicted_probability").reset_index()
    wide.to_csv(OUT / "predictions/georgia_cd_predictions_wide.csv", index=False,
                encoding="utf-8-sig")
    invdf = pd.DataFrame(inv)
    invdf.to_csv(OUT / "manifests/cd_inference_model_inventory.csv", index=False,
                 encoding="utf-8-sig")
    manifest = {"n_predictions": len(pred), "n_records": 7464, "n_models": 9,
                "n_seeds": 3, "device": DEV,
                "seeds": list(SEEDS), "models": [m[0] for m in MODELS],
                "predictions_sha256": sha(OUT / "predictions/georgia_cd_predictions_long.csv"),
                "elapsed_sec": round(time.time() - t0, 1)}
    (OUT / "manifests/predictions_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

