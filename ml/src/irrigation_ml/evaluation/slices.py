from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import regression_metrics


def by_mask(y, yhat, y_base, masks: dict[str, np.ndarray]) -> dict:
    """natural_drying (tiêu chí chính) và irrigated (báo cáo riêng, không phải 'nếu không tưới')."""
    return {k: regression_metrics(y[m], yhat[m], y_base[m]) for k, m in masks.items()
            if k in ("natural_drying", "irrigated")}


def by_hour(y, yhat, y_base, timestamps, local_tz: str, bins: list[int]) -> dict:
    h = pd.DatetimeIndex(pd.to_datetime(timestamps, utc=True)).tz_convert(local_tz).hour.to_numpy()
    out = {}
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (h >= lo) & (h < hi)
        out[f"{lo:02d}-{hi:02d}h"] = regression_metrics(y[m], yhat[m], y_base[m])
    return out
