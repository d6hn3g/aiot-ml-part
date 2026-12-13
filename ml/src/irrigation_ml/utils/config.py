"""Nạp cấu hình YAML. Mọi tham số nằm trong configs/, không hard-code trong mã."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

CONFIG_FILES = [
    "data", "quality", "features", "windows", "split", "baseline", "rf", "lstm",
    "eval", "serving", "simulation",
]

DEFAULT_CONFIG_DIR = Path(__file__).resolve().parents[3] / "configs"


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(config_dir: str | Path | None = None, overrides: list[str | Path] | None = None) -> dict[str, Any]:
    cdir = Path(config_dir) if config_dir else DEFAULT_CONFIG_DIR
    cfg: dict[str, Any] = {}
    for name in CONFIG_FILES:
        p = cdir / f"{name}.yaml"
        cfg[name] = yaml.safe_load(p.read_text(encoding="utf-8")) if p.exists() else {}
    for ov in overrides or []:
        cfg = deep_merge(cfg, yaml.safe_load(Path(ov).read_text(encoding="utf-8")) or {})
    cfg["_config_dir"] = str(cdir)
    return cfg


def resolve_features(cfg: dict, model: str) -> list[str]:
    light = cfg["features"].get("light_column", "lux")
    return [f.replace("{light}", light) for f in cfg["features"][model]]


def config_hash(cfg: dict) -> str:
    clean = {k: v for k, v in cfg.items() if not k.startswith("_")}
    return hashlib.sha256(json.dumps(clean, sort_keys=True, default=str).encode()).hexdigest()[:12]
