from __future__ import annotations

import json
from pathlib import Path

import yaml

from ..models.base import ForecastModel, load_model
from ..scaling.scaler import MinMaxScaler


def save_bundle(d: str | Path, model: ForecastModel, cfg: dict, metadata: dict, lookback: int, horizon: int) -> Path:
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    model.save(d)
    model.scaler.to_json(d / "scaler.json")
    (d / "features.json").write_text(json.dumps(
        {"model": model.name, "features": model.features, "lookback": lookback, "horizon": horizon}, indent=2))
    clean = {k: v for k, v in cfg.items() if not k.startswith("_")}
    (d / "config.yaml").write_text(yaml.safe_dump(clean, allow_unicode=True, sort_keys=False), encoding="utf-8")
    (d / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return d


def load_bundle(d: str | Path) -> tuple[ForecastModel, dict, dict, dict]:
    d = Path(d)
    feats = json.loads((d / "features.json").read_text())
    scaler = MinMaxScaler.from_json(d / "scaler.json")
    model = load_model(d, feats["features"], scaler)
    cfg = yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8"))
    meta = json.loads((d / "metadata.json").read_text(encoding="utf-8"))
    return model, feats, cfg, meta
