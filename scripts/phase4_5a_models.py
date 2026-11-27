# -*- coding: utf-8 -*-
"""Phase 4.5A：冻结模型与预处理资产清单（只读，不推理）。"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
CK = ROOT / "outputs/phase3_final_test/checkpoints"
R = ROOT / "reports"
SEEDS = (20251019, 20251020, 20251021)

rows = []
for task in ("MI", "CD"):
    for seed in SEEDS:
        for arch in ("resnet", "tcn"):
            cor = CK / f"{task}_{seed}_Corig_{arch}.pt"
            bb = CK / f"{task}_{seed}_fusion_bb_{arch}.pt"
            for model, path in ((f"C-original-{arch}", cor), (f"fusion-backbone-{arch}", bb)):
                rec = {"task": task, "seed": seed, "model": model,
                       "file": path.name, "exists": path.exists()}
                if path.exists():
                    ck = torch.load(path, map_location="cpu", weights_only=False)
                    rec.update({"has_state_dict": "state_dict" in ck,
                                "has_norm_stats": "norm_mean" in ck and "norm_std" in ck,
                                "has_threshold": "threshold" in ck,
                                "threshold": float(ck.get("threshold", float("nan"))),
                                "epochs": ck.get("epochs")})
                rows.append(rec)
            for grp in ("C-only", "C+A+B"):
                head = CK / f"{task}_{seed}_{grp.replace('+','')}_{arch}_head.pt"
                rec = {"task": task, "seed": seed, "model": f"{grp}-{arch}",
                       "file": head.name, "exists": head.exists()}
                if head.exists():
                    hk = torch.load(head, map_location="cpu", weights_only=False)
                    rec.update({"has_state_dict": "state_dict" in hk,
                                "has_norm_stats": False,
                                "has_threshold": "threshold" in hk,
                                "threshold": float(hk.get("threshold", float("nan"))),
                                "has_preproc": "preproc" in hk,
                                "epochs": hk.get("epochs")})
                rows.append(rec)
        for grp in ("A", "B", "AB"):
            job = CK / f"{task}_{seed}_{grp}_hgb.joblib"
            rec = {"task": task, "seed": seed, "model": f"{grp.replace('AB','A+B')}-hgb",
                   "file": job.name, "exists": job.exists()}
            if job.exists():
                import joblib
                obj = joblib.load(job)
                rec.update({"has_state_dict": "model" in obj,
                            "has_norm_stats": False,
                            "has_threshold": "threshold" in obj,
                            "threshold": float(obj.get("threshold", float("nan"))),
                            "has_preproc": False})
            rows.append(rec)

df = pd.DataFrame(rows)
df.to_csv(R / "phase4_5A_frozen_model_inventory.csv", index=False, encoding="utf-8-sig")
summary = {
    "n_rows": len(df), "n_missing": int((~df.exists).sum()),
    "missing": df[~df.exists][["task", "seed", "model", "file"]].to_dict("records"),
    "n_with_threshold": int(df.has_threshold.fillna(False).sum()),
    "n_with_norm_stats": int(df.has_norm_stats.fillna(False).sum()),
    "n_heads_with_preproc": int(df.has_preproc.fillna(False).sum()),
}
(R / "phase4_5A_frozen_model_summary.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print("model inventory written")
