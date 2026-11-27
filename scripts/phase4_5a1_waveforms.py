# -*- coding: utf-8 -*-
"""Phase 4.5A.1：校准后波形抽样与逐导联统计（只读，不推理）。"""
from __future__ import annotations

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.ecgbase.config import load_project_config  # noqa: E402
from src.ecgbase.io import CANONICAL_LEADS, parse_header, read_matv4  # noqa: E402

cfg = load_project_config()
G = Path(__file__).resolve().parents[1] / "data" / "raw" / "georgia"
OUT = ROOT / "reports/phase4_5A1_waveform_samples"
OUT.mkdir(exist_ok=True)

fixed = ["E00001", "E00263", "E00344", "E04603", "E06072", "E06909",
         "E00145", "E00841", "E10000", "E01000"]
random.seed(20251019)
all_ids = sorted(p.stem for p in G.glob("*.hea"))
rest = [x for x in all_ids if x not in fixed]
sample = fixed + random.sample(rest, 10)

rows = []
for rid in sample:
    hp = G / f"{rid}.hea"
    h = parse_header(hp)
    data, _ = read_matv4(hp.parent / h.file_names[0])
    raw = np.ascontiguousarray(data.T)
    # 官方 v1.0.3 header：gain=1000.0, baseline=0（已逐导联核验）
    mv = raw.astype(np.float64) / 1000.0
    for i, lead in enumerate(h.lead_names):
        rows.append({
            "record_id": rid, "lead": lead, "fs": h.fs, "n_samples": h.n_samples,
            "raw_min": int(raw[:, i].min()), "raw_max": int(raw[:, i].max()),
            "raw_p2p": int(int(raw[:, i].max()) - int(raw[:, i].min())),
            "mv_old4880_min": float(raw[:, i].min() / 4880.0),
            "mv_old4880_max": float(raw[:, i].max() / 4880.0),
            "mv_old4880_std": float(raw[:, i].std() / 4880.0),
            "mv_official1000_min": float(mv[:, i].min()),
            "mv_official1000_max": float(mv[:, i].max()),
            "mv_official1000_std": float(mv[:, i].std()),
            "mv_official1000_p2p": float(mv[:, i].max() - mv[:, i].min()),
        })
    fig, axes = plt.subplots(4, 3, figsize=(12, 7), sharex=True)
    for i, ax in enumerate(axes.ravel()):
        if i >= len(h.lead_names):
            ax.axis("off")
            continue
        t = np.arange(raw.shape[0]) / h.fs
        ax.plot(t, mv[:, i], lw=0.5, color="#1f4e79")
        ax.set_title(h.lead_names[i], fontsize=8)
        ax.tick_params(labelsize=6)
        ax.grid(alpha=0.2, lw=0.3)
    fig.suptitle(f"Georgia {rid} — official v1.0.3 header, gain=1000/mV, baseline=0", fontsize=10)
    fig.supxlabel("time (s)", fontsize=8)
    fig.supylabel("mV", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / f"{rid}.png", dpi=140)
    plt.close(fig)

pd.DataFrame(rows).to_csv(ROOT / "reports/phase4_5A1_calibration_samples.csv",
                          index=False, encoding="utf-8-sig")
print("samples", len(sample), "plots", len(list(OUT.glob('*.png'))))
