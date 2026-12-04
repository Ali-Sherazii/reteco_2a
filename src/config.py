"""Experiment configs: JSON files, optionally extending a parent via "extends"."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_config(path) -> dict:
    p = Path(path)
    p = p if p.is_absolute() else ROOT / p
    cfg = json.loads(p.read_text(encoding="utf-8"))
    if "extends" in cfg:
        base = load_config(cfg["extends"])
        base.pop("description", None)
        cfg = {**base, **{k: v for k, v in cfg.items() if k != "extends"}}
    cfg["_config_file"] = p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else str(p)
    return cfg


def rooted(path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p
