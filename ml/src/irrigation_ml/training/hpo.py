"""Tìm kiếm lưới NHỎ, chỉ dựa trên Validation (không bao giờ nhìn Test)."""
from __future__ import annotations

import itertools

from ..evaluation.metrics import regression_metrics
from .trainer import fit_one


def grid_search(name: str, base_params: dict, grid: dict, features, scaler, train, val) -> tuple[dict, list[dict]]:
    keys = list(grid)
    trials = []
    for combo in itertools.product(*(grid[k] for k in keys)):
        params = {**base_params, **dict(zip(keys, combo))}
        m = fit_one(name, params, features, scaler, train, val)
        mae = regression_metrics(val.y, m.predict(val.X), val.sm_t)["mae"]
        trials.append({"params": {k: params[k] for k in keys}, "val_mae": mae})
    best = min(trials, key=lambda t: t["val_mae"])
    return {**base_params, **best["params"]}, trials
