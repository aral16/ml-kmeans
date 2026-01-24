# src/config.py
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml


def read_yaml(path: str | Path) -> Dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError("Config YAML must parse to a dict at the top level.")
    return cfg


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def get_paths(cfg: Dict[str, Any]) -> Dict[str, Path]:
    out_cfg = cfg.get("output", {})
    out_dir = Path(out_cfg.get("out_dir", "."))
    return {
        "out_dir": out_dir,
        "models_dir": out_dir / out_cfg.get("models_dir", "models"),
        "reports_dir": out_dir / out_cfg.get("reports_dir", "reports"),
        "processed_dir": out_dir / out_cfg.get("processed_dir", "data/processed"),
    }
