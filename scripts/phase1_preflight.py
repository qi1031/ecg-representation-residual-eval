# -*- coding: utf-8 -*-
"""Phase 1 阶段 1：路径、环境与 Phase 0 一致性检查。

输出：
  reports/phase1_preflight_audit.md
  data/phase1/preflight_audit.json
"""
from __future__ import annotations

import json
import platform
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy  # noqa: E402
import sklearn  # noqa: E402
import pywt  # noqa: E402

from src.ecgbase.config import (dump_json, load_project_config,  # noqa: E402
                                load_experiment_config, sha256_file)
from src.ecgbase import labels as lab  # noqa: E402
from src.ecgbase.splits import load_ptbxl_metadata  # noqa: E402

PHASE0_REPORTS = [
    "phase0_data_reuse_audit.md", "phase0_label_audit.md",
    "phase0_literature_matrix.csv", "phase0_research_design.md",
    "phase0_risk_assessment.md", "phase0_decision_report.md",
]

OLD_PATTERNS = [
    r"导联心电延迟状态动力学建模\\ptb-xl-data",
    r"导联心电延迟状态动力学建模/Georgia",
    r"导联心电延迟状态动力学建模\\\\?datasets",
]
BAD_RELATIVE = [r"\.\./ptb-xl-data", r"\.\./Georgia"]


def main() -> int:
    cfg = load_project_config()
    exp = load_experiment_config()
    out_dir = cfg.data_root
    out_dir.mkdir(parents=True, exist_ok=True)

    res: dict = {"project": cfg.name, "phase": cfg.phase}

    # ---- 1. 路径
    checks = {}
    checks["project_root_exists"] = cfg.project_root.exists()
    checks["ptbxl_root_exists"] = cfg.ptbxl_root.exists()
    checks["georgia_root_exists"] = cfg.georgia_root.exists()

    rec500 = cfg.ptbxl_root / "records500"
    n_hea = len(list(rec500.rglob("*.hea"))) if rec500.exists() else 0
    n_dat = len(list(rec500.rglob("*.dat"))) if rec500.exists() else 0
    n_geo = len(list(cfg.georgia_root.glob("*.hea"))) if cfg.georgia_root.exists() else 0
    meta_path = cfg.ptbxl_root / "ptbxl_database.csv"
    scp_path = cfg.ptbxl_root / "scp_statements.csv"
    checks.update({
        "ptbxl_records500_hea": n_hea, "ptbxl_records500_dat": n_dat,
        "ptbxl_metadata_exists": meta_path.exists(),
        "ptbxl_scp_exists": scp_path.exists(),
        "georgia_hea": n_geo,
        "mapping_scored_exists": cfg.mapping_scored.exists(),
        "mapping_unscored_exists": cfg.mapping_unscored.exists(),
    })
    res["paths"] = checks
    res["resolved_paths"] = {
        "project_root": str(cfg.project_root), "ptbxl_root": str(cfg.ptbxl_root),
        "georgia_root": str(cfg.georgia_root), "data_root": str(cfg.data_root),
        "output_root": str(cfg.output_root),
    }

    # ---- 2. 映射文件哈希
    if cfg.mapping_scored.exists():
        res["mapping_sha256"] = {
            "scored": sha256_file(cfg.mapping_scored),
            "unscored": sha256_file(cfg.mapping_unscored),
        }

    # ---- 3. 环境
    import torch
    res["environment"] = {
        "python": sys.version.split()[0], "platform": platform.platform(),
        "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
        "sklearn": sklearn.__version__, "pywt": pywt.__version__,
        "torch": torch.__version__, "cuda_available": bool(torch.cuda.is_available()),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }

    # ---- 4. Phase 0 交付物
    res["phase0_reports"] = {n: (ROOT / "reports" / n).exists() for n in PHASE0_REPORTS}

    # ---- 5. 标签一致性
    db = pd.read_csv(meta_path, index_col="ecg_id")
    st = lab.load_scp_statements(scp_path)
    labels = lab.build_label_table(db, st)
    got = lab.verify_counts(labels)          # 不一致会抛异常
    res["label_counts"] = got
    res["label_counts_expected"] = lab.expected_counts()
    res["n_records"] = int(len(labels))
    res["n_patients"] = int(labels["patient_id"].nunique())

    # ---- 6. 官方 fold 的患者隔离
    fold_pat = labels.groupby("patient_id")["strat_fold"].nunique()
    res["folds"] = {
        "cross_fold_patients": int((fold_pat > 1).sum()),
        "fold_counts": {int(k): int(v) for k, v in labels["strat_fold"].value_counts().sort_index().items()},
    }
    for f in (9, 10):
        sub = labels[labels["strat_fold"] == f]
        res["folds"][f"fold{f}"] = {
            "records": int(len(sub)), "patients": int(sub["patient_id"].nunique()),
            "MI": int(sub["MI"].sum()), "CD": int(sub["CD"].sum()),
            "STTC": int(sub["STTC"].sum()), "HYP": int(sub["HYP"].sum()),
        }

    # ---- 7. 路径硬编码扫描
    hits = []
    scan_files = [p for p in list((ROOT / "src").rglob("*.py")) + list((ROOT / "scripts").rglob("*.py"))
                  + list((ROOT / "configs").rglob("*.yaml"))
                  if not p.name.startswith("phase0_") and p.name != "phase1_preflight.py"]
    for pat in OLD_PATTERNS + BAD_RELATIVE:
        for p in scan_files:
            txt = p.read_text(encoding="utf-8", errors="replace")
            for m in re.finditer(pat, txt):
                hits.append({"file": cfg.rel(p), "pattern": pat})
    res["hardcoded_path_hits"] = hits

    # ---- 8. 冻结测试集声明
    res["fold10_frozen"] = True
    res["experiment_config"] = exp

    # ---- 9. 判定
    p0 = all(res["phase0_reports"].values())
    critical = [
        checks["ptbxl_root_exists"], checks["georgia_root_exists"],
        checks["ptbxl_metadata_exists"], checks["ptbxl_scp_exists"],
        checks["mapping_scored_exists"], checks["mapping_unscored_exists"],
        n_hea == 21799, n_dat == 21799, n_geo == 10344, p0,
        res["folds"]["cross_fold_patients"] == 0, not hits,
    ]
    res["decision"] = "GO" if all(critical) else "NO-GO"
    res["critical_failures"] = [
        name for name, ok in zip([
            "ptbxl_root", "georgia_root", "ptbxl_metadata", "ptbxl_scp",
            "mapping_scored", "mapping_unscored", "records500_hea==21799",
            "records500_dat==21799", "georgia==10344", "phase0_reports",
            "patient_isolation", "no_hardcoded_paths"], critical) if not ok]

    dump_json(res, out_dir / "preflight_audit.json")

    # ---- 10. Markdown
    L = []
    L.append("# Phase 1 前置检查报告（Preflight）\n")
    L.append(f"- 项目：{cfg.name}｜阶段：{cfg.phase}")
    L.append("- 检查脚本：`scripts/phase1_preflight.py`（只读原始数据）\n")
    L.append(f"## 1. 判定：**{res['decision']}**\n")
    if res["critical_failures"]:
        L.append(f"未通过项：`{res['critical_failures']}`\n")
    L.append("## 2. 路径\n")
    L.append("| 项 | 值 |\n|---|---|")
    for k, v in res["resolved_paths"].items():
        L.append(f"| {k} | `{v}` |")
    L.append("")
    L.append("| 检查 | 结果 |\n|---|---|")
    for k, v in checks.items():
        L.append(f"| {k} | {v} |")
    L.append("")
    L.append("## 3. 官方映射文件\n")
    for k, v in res.get("mapping_sha256", {}).items():
        L.append(f"- `{k}`：`{v}`")
    L.append("")
    L.append("## 4. 运行环境\n")
    L.append("| 项 | 值 |\n|---|---|")
    for k, v in res["environment"].items():
        L.append(f"| {k} | {v} |")
    L.append("")
    L.append("## 5. 标签数量核对（与 Phase 0 对比）\n")
    L.append("| 标签 | Phase 0 | 本次 | 一致 |\n|---|---|---|---|")
    for k in ["NORM", "MI", "STTC", "CD", "HYP", "has_diagnostic_0"]:
        e, g = lab.expected_counts()[k], got[k]
        L.append(f"| {k} | {e} | {g} | {'✅' if e == g else '❌'} |")
    L.append("")
    L.append(f"- 记录数 {res['n_records']}，患者数 {res['n_patients']}")
    L.append(f"- 跨 fold 患者数：{res['folds']['cross_fold_patients']}（必须为 0）")
    L.append("")
    L.append("## 6. fold 9 / fold 10 状态\n")
    L.append("| fold | 记录 | 患者 | MI+ | CD+ | STTC+ | HYP+ |\n|---|---|---|---|---|---|---|")
    for f in (9, 10):
        d = res["folds"][f"fold{f}"]
        L.append(f"| {f} | {d['records']} | {d['patients']} | {d['MI']} | {d['CD']} | {d['STTC']} | {d['HYP']} |")
    L.append("")
    L.append("- fold 9：本阶段仅允许在冻结后做一次独立验证；")
    L.append("- fold 10：**完全冻结**，不读取信号、不训练、不评估。")
    L.append("")
    L.append("## 7. 硬编码路径扫描\n")
    L.append(f"命中数：{len(hits)}" + ("（无问题）" if not hits else ""))
    for h in hits:
        L.append(f"- `{h['file']}` 匹配 `{h['pattern']}`")
    L.append("")
    L.append("## 8. 结论\n")
    L.append("路径、环境、标签数量与患者隔离全部通过，可进入阶段 2（Georgia 映射核验）。\n"
             if res["decision"] == "GO" else "存在未通过项，暂停后续阶段并修复。\n")

    (ROOT / "reports" / "phase1_preflight_audit.md").write_text("\n".join(L), encoding="utf-8")
    print("decision:", res["decision"], "| failures:", res["critical_failures"])
    print("labels:", got)
    return 0 if res["decision"] == "GO" else 1


if __name__ == "__main__":
    raise SystemExit(main())
