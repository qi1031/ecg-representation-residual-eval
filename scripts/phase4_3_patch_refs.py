# -*- coding: utf-8 -*-
"""Phase 4.3：参考文献核验报告与 TODO 更新到 19 条。"""
from __future__ import annotations

from pathlib import Path

R = Path(__file__).resolve().parents[1] / "reports"
V = R / "phase4_1_reference_verification.md"
s = V.read_text(encoding="utf-8")

pairs = [
    ("- **唯一权威来源**：`reports/phase4_2_reference_status.csv`",
     "- **唯一权威来源**：`reports/phase4_2_reference_status.csv`（Phase 4.3 起为 19 条：18 条原有 + 1 条新增 PTB-XL 基准）"),
    ("| `needs_verification` | **9** | agstdf2026, liang2024ensemble, concurrent2024, radiation2024, earlymi2022, multiphase2024, jrqa2024, liu2022acs, sun2020cdg |",
     "| `needs_verification` | **10** | agstdf2026, liang2024ensemble, concurrent2024, radiation2024, earlymi2022, multiphase2024, jrqa2024, liu2022acs, sun2020cdg, strodthoff2021benchmarks |"),
    ("| 合计 | **18** | — |", "| 合计 | **19** | — |"),
    ("| 18 | hannun2019cardiologist | ✅ | ✅ | ✅ | ✅ | full | complete |",
     "| 18 | hannun2019cardiologist | ✅ | ✅ | ✅ | ✅ | full | complete |\n| 19 | strodthoff2021benchmarks | ✅ | ✅ | ⚠️ 未核验 | ⚠️ 未核验 | partial | needs_verification |"),
    ("## 5. 需人工核验的 9 条（详见 `paper/phase4/REFERENCE_TODO.md`）",
     "## 5. 需人工核验的 10 条（详见 `paper/phase4/REFERENCE_TODO.md`）"),
    ("9. sun2020cdg（卷期页、DOI、作者）",
     "9. sun2020cdg（卷期页、DOI、作者）\n10. strodthoff2021benchmarks（作者列表、卷期页、DOI；Phase 4.3 新增，用于 PTB-XL 深度基准）"),
    ("18 条文献全部被正文引用并出现在 PDF 参考文献表；其中 **5 条元数据完整、4 条仅作者列表不完整、9 条需人工核验**。",
     "19 条文献全部被正文引用并出现在 PDF 参考文献表；其中 **5 条元数据完整、4 条仅作者列表不完整、10 条需人工核验**（6 条作者为占位）。"),
]
for old, new in pairs:
    n = s.count(old)
    assert n == 1, f"expected 1, got {n}: {old[:60]}"
    s = s.replace(old, new)
V.write_text(s, encoding="utf-8")

T = R.parent / "paper/phase4/REFERENCE_TODO.md"
t = T.read_text(encoding="utf-8")
t = t.replace("- 状态汇总：**complete 5 / usable_partial_authors 4 / needs_verification 9**（其中 6 条作者为占位）",
              "- 状态汇总：**complete 5 / usable_partial_authors 4 / needs_verification 10**（其中 6 条作者为占位；19 条 = 18 条原有 + 1 条新增）")
t = t.replace("## A. needs_verification（9 条，投稿前必须核验）",
              "## A. needs_verification（10 条，投稿前必须核验）")
t = t.replace("| 9 | `sun2020cdg` | 卷期/页码；DOI；作者列表 | CNKI / 万方（自动化学报 2020） | 现仅确认期刊与年份 |",
              "| 9 | `sun2020cdg` | 卷期/页码；DOI；作者列表 | CNKI / 万方（自动化学报 2020） | 现仅确认期刊与年份 |\n| 10 | `strodthoff2021benchmarks` | 作者列表；卷期/页码；DOI | IEEE Xplore / Crossref（IEEE JBHI 2021） | Phase 4.3 新增：PTB-XL 深度基准 |")
T.write_text(t, encoding="utf-8")
print("updated verification report and TODO")
