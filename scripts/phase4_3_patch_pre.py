# -*- coding: utf-8 -*-
"""Phase 4.3 收尾：清除残留的 'pre-registered/预注册' 措辞。"""
from __future__ import annotations

from pathlib import Path

P = Path(__file__).resolve().parents[1] / "paper/phase4"

EN = [
    ("and the pre-registered metrics were computed once",
     "and the metrics pre-specified in the frozen protocol were computed once"),
    ("add a quantified, pre-registered residual test",
     "add a quantified residual test pre-specified in the frozen protocol"),
]
TEX = [
    ("and the pre-registered metrics were computed once",
     "and the metrics pre-specified in the frozen protocol were computed once"),
    ("add a quantified, pre-registered residual test",
     "add a quantified residual test pre-specified in the frozen protocol"),
]
ZH = [
    ("预注册指标一次性计算", "冻结协议中预先指定的指标一次性计算"),
    ("一个可量化的预注册残余检验", "一个可量化的、在冻结协议中预先指定的残余检验"),
]

for name, pairs in (("manuscript_en.md", EN), ("main.tex", TEX), ("manuscript_zh.md", ZH)):
    p = P / name
    s = p.read_text(encoding="utf-8")
    before = s.count("pre-registered") + s.count("预注册")
    for old, new in pairs:
        if s.count(old) == 1:
            s = s.replace(old, new)
    p.write_text(s, encoding="utf-8")
    after = s.count("pre-registered") + s.count("预注册")
    print(f"{name}: {before} -> {after}")
