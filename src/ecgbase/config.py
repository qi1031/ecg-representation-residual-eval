# -*- coding: utf-8 -*-
"""项目级配置加载。所有数据路径集中在此，禁止在其它 Python 文件中硬编码。"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"


@dataclass
class ProjectConfig:
    name: str
    phase: str
    project_root: Path
    ptbxl_root: Path
    georgia_root: Path
    mapping_scored: Path
    mapping_unscored: Path
    data_root: Path
    output_root: Path
    sampling_rate: int
    source_sampling_rate: int
    random_seeds: List[int]
    label_names: List[str]
    leads: List[str]

    def rel(self, p: Path) -> str:
        """返回相对 project_root 的可移植字符串。"""
        try:
            return str(p.relative_to(self.project_root)).replace("\\", "/")
        except ValueError:
            return str(p)


def _abs(root: Path, value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else (root / p)


def load_project_config(path: str | Path | None = None) -> ProjectConfig:
    cfg_path = Path(path) if path else CONFIG_DIR / "project.yaml"
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    raw_root = Path(raw["project_root"])
    root = raw_root if raw_root.is_absolute() else (PROJECT_ROOT / raw_root).resolve()
    return ProjectConfig(
        name=raw["project"]["name"],
        phase=raw["project"]["phase"],
        project_root=root,
        ptbxl_root=_abs(root, raw["ptbxl_root"]),
        georgia_root=_abs(root, raw["georgia_root"]),
        mapping_scored=_abs(root, raw["mapping_scored"]),
        mapping_unscored=_abs(root, raw["mapping_unscored"]),
        data_root=_abs(root, raw["data_root"]),
        output_root=_abs(root, raw["output_root"]),
        sampling_rate=int(raw["sampling_rate"]),
        source_sampling_rate=int(raw["source_sampling_rate"]),
        random_seeds=[int(s) for s in raw["random_seeds"]],
        label_names=list(raw["label_names"]),
        leads=list(raw["leads"]),
    )


def load_experiment_config(path: str | Path | None = None) -> Dict[str, Any]:
    cfg_path = Path(path) if path else CONFIG_DIR / "phase1_mve.yaml"
    return yaml.safe_load(cfg_path.read_text(encoding="utf-8"))


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_tree(root: Path, patterns=("*.py",)) -> str:
    """对目录下所有匹配文件做稳定排序后整体哈希，用于代码版本登记。"""
    h = hashlib.sha256()
    files = sorted(p for pat in patterns for p in root.rglob(pat) if "__pycache__" not in p.parts)
    for p in files:
        h.update(str(p.relative_to(root)).replace("\\", "/").encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def dump_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
