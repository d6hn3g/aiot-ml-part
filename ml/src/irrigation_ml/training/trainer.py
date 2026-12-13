"""Huấn luyện một mô hình trên Train, chọn bằng Validation. Test KHÔNG được chạm tới ở đây."""
from __future__ import annotations

import time

import numpy as np

from ..evaluation.metrics import regression_metrics
from ..evaluation.report import evaluate_windows
from ..models.registry import MODELS
from ..scaling.scaler import MinMaxScaler
from ..windowing.sliding_window import WindowSet
from .seed import set_seed

MODEL_PARAM_KEYS = {"model", "hpo_grid", "seeds"}


def model_params(model_cfg: dict) -> dict:
    return {k: v for k, v in model_cfg.items() if k not in MODEL_PARAM_KEYS}


def fit_one(name: str, params: dict, features: list[str], scaler: MinMaxScaler, train: WindowSet,
            val: WindowSet | None):
    set_seed(int(params.get("seed", 0)))
    model = MODELS[name](features, scaler, params)
    t0 = time.perf_counter()
    model.fit(train.X, train.y, val.X if val is not None else None, val.y if val is not None else None)
    model.history["fit_seconds"] = time.perf_counter() - t0
    return model


def train_with_seeds(name: str, params: dict, seeds: list[int], features, scaler, train, val, cfg):
    """Nhiều seed -> báo cáo trung bình ± độ lệch chuẩn; giữ seed có MAE validation tốt nhất."""
    runs = []
    for s in seeds:
        m = fit_one(name, {**params, "seed": int(s)}, features, scaler, train, val)
        runs.append((regression_metrics(val.y, m.predict(val.X), val.sm_t)["mae"], s, m))
    maes = np.array([r[0] for r in runs])
    best = min(runs, key=lambda r: r[0])
    summary = {"seeds": [int(r[1]) for r in runs], "val_mae_per_seed": maes.tolist(),
               "val_mae_mean": float(maes.mean()), "val_mae_std": float(maes.std(ddof=1)) if len(maes) > 1 else 0.0,
               "selected_seed": int(best[1])}
    return best[2], summary


def validate(model, val: WindowSet, cfg: dict) -> dict:
    return evaluate_windows(val, model.predict(val.X), cfg)
