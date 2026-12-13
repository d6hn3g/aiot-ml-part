import numpy as np

from __future__ import annotations
from .metrics import regression_metrics


def by_band(y, yhat, y_base, sm_t, bands: dict, near: list[float] | None = None) -> dict:
    """Theo vùng ẩm của SM_t (khô / trung gian / ẩm) + đoạn gần ngưỡng tưới."""
    out = {}
    for name, (lo, hi) in bands.items():
        m = (sm_t >= lo) & (sm_t < hi)
        out[name] = regression_metrics(y[m], yhat[m], y_base[m])
    if near:
        m = (sm_t >= near[0]) & (sm_t <= near[1])
        out["near_threshold"] = regression_metrics(y[m], yhat[m], y_base[m])
    return out
