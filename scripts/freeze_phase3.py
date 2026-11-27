# -*- coding: utf-8 -*-
"""Phase 3 协议冻结记录（在训练前、访问 fold 10 之前）。"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ecgbase.config import dump_json, load_project_config  # noqa: E402

cfg = load_project_config()
P3 = ROOT / "outputs" / "phase3_final_test"
(P3 / "metrics").mkdir(parents=True, exist_ok=True)
prereg = json.loads((ROOT / "reports" / "phase3_final_test_preregistration.json").read_text(encoding="utf-8"))
frozen = {
    "frozen_at": datetime.now().isoformat(timespec="seconds"),
    "statement": "Phase 3 的最终训练规则、模型清单、阈值规则、评价与统计方案自此冻结；"
                 "fold 10 在任何训练/阈值/模型选择完成前不得访问。",
    "locked_sha256": prereg["locked_sha256"],
    "code_sha256": prereg["code_sha256"],
    "prereg_sha256": prereg["locked_sha256"].get("reports/phase3_final_test_preregistration.json", ""),
    "fold10_accessed_before_freeze": False,
}
dump_json(frozen, P3 / "metrics" / "frozen_protocol.json")
print("phase3 frozen at", frozen["frozen_at"])
