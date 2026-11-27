# -*- coding: utf-8 -*-
"""Phase 4.6 交付物 SHA-256 清单。"""
from __future__ import annotations

import hashlib
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "reports"
P = ROOT / "paper/phase4"
DEST = R / "phase4_6_manifest_sha256.txt"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


files = [
    R / "phase4_6_georgia_results_audit.md",
    R / "phase4_6_seed_variability_audit.md",
    R / "phase4_6_external_comparison_audit.md",
    R / "phase4_6_cross_database_comparison.md",
    R / "phase4_6_preprocessing_revision.md",
    R / "phase4_6_manuscript_revision_log.md",
    R / "phase4_6_pdfcheck.md",
    R / "phase4_6_submission_readiness.md",
    R / "phase4_6_audit.json",
    R / "phase4_6_recomputed_metrics.csv",
    R / "phase4_6_metric_recompute_check.csv",
    R / "phase4_6_seed_variability.csv",
    R / "phase4_6_pairwise_holm.csv",
    R / "phase4_6_cross_database.csv",
    ROOT / "outputs/phase4_6_ref_crossref.json",
    P / "manuscript_en.md",
    P / "manuscript_zh.md",
    P / "main.tex",
    P / "main.pdf",
    P / "main.bbl",
    P / "references.bib",
    P / "REFERENCE_TODO.md",
    P / "tables/t9_georgia_main.tex",
    P / "tables/t10_georgia_comparison.tex",
    P / "tables/t13_georgia_seed.tex",
    P / "tables/t14_georgia_mapping.tex",
    P / "figures/fig1_study_flow.png",
    P / "scripts/make_figures.py",
    ROOT / "scripts/phase4_6_audit.py",
    ROOT / "scripts/phase4_6_make_georgia_tables.py",
    ROOT / "scripts/phase4_6_hash_manifest.py",
    ROOT / "backups/phase4_before_phase4_6_20261113_SHA256.txt",
]
lines = ["# Phase 4.6 manifest SHA-256",
         f"# generated: {datetime.now().isoformat(timespec='seconds')}",
         "# path\tbytes\tsha256"]
for p in files:
    assert p.exists(), p
    lines.append(f"{p.relative_to(ROOT).as_posix()}\t{p.stat().st_size}\t{sha(p)}")
DEST.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines[:4]))
print(f"wrote {DEST} ({len(lines)-3} entries)")
