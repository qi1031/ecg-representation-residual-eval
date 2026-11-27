# -*- coding: utf-8 -*-
"""Phase 4.5A 探索：Georgia header 字段、记录配对与样本。只读。"""
from __future__ import annotations

import collections
import json
from pathlib import Path

G = Path(__file__).resolve().parents[1] / "data" / "raw" / "georgia"
heads = sorted(G.glob("*.hea"))
mats = sorted(G.glob("*.mat"))
out = {"n_hea": len(heads), "n_mat": len(mats),
       "hea_only": sorted(set(p.stem for p in heads) - set(p.stem for p in mats)),
       "mat_only": sorted(set(p.stem for p in mats) - set(p.stem for p in heads))}

key_counter = collections.Counter()
dx_samples, multi, n_dx = [], [], 0
lengths = collections.Counter()
for p in heads:
    lines = p.read_text(encoding="latin-1").splitlines()
    meta = {}
    for ln in lines:
        if ln.startswith("#"):
            k, _, v = ln[1:].partition(":")
            meta[k.strip()] = v.strip()
            key_counter[k.strip()] += 1
    lengths[lines[0].split()[3] if len(lines[0].split()) > 3 else "?"] += 1
    if "Dx" in meta and meta["Dx"].strip():
        n_dx += 1
        dx_samples.append((p.stem, meta["Dx"]))
        if any(c in meta["Dx"] for c in ",; |"):
            multi.append((p.stem, meta["Dx"]))
out.update({"meta_keys": key_counter, "n_dx": n_dx,
            "dx_first20": dx_samples[:20], "n_multi_like": len(multi),
            "multi_first20": multi[:20], "fs_counter": lengths,
            "header_first": heads[0].read_text(encoding="latin-1")})
Path("reports/_tmp_georgia_explore.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print("written")

