# -*- coding: utf-8 -*-
"""把敏感性脚本的舍入改为 half-up（与 Phase 3 报告一致）。"""
from pathlib import Path

p = Path(__file__).resolve().parent / "phase4_2_sensitivity_paired.py"
s = p.read_text(encoding="utf-8")

s = s.replace("import numpy as np  # noqa: E402",
              "import numpy as np  # noqa: E402\nfrom decimal import Decimal, ROUND_HALF_UP  # noqa: E402", 1)

helper = (
    "def r4(x: float) -> float:\n"
    '    """四舍五入到 4 位（half-up），与 Phase 3 报告保持一致。"""\n'
    '    return float(Decimal(str(x)).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP))\n\n'
)
s = s.replace("SEED = 20251019", helper + "SEED = 20251019", 1)

s = s.replace('"point_a": round(float(ma[metric]), 4), "point_b": round(float(mb[metric]), 4),',
              '"point_a": r4(float(ma[metric])), "point_b": r4(float(mb[metric])),')
s = s.replace('"delta": round(float(mb[metric] - ma[metric]), 4),',
              '"delta": r4(float(mb[metric] - ma[metric])),')
s = s.replace('"boot_mean": round(float(np.mean(d)), 4) if len(d) else np.nan,',
              '"boot_mean": r4(float(np.mean(d))) if len(d) else np.nan,')
s = s.replace('"ci_low": round(float(lo), 4) if len(d) else np.nan,',
              '"ci_low": r4(float(lo)) if len(d) else np.nan,')
s = s.replace('"ci_high": round(float(hi), 4) if len(d) else np.nan,',
              '"ci_high": r4(float(hi)) if len(d) else np.nan,')
p.write_text(s, encoding="utf-8")
print("rounding patched:", s.count("r4(float("))
