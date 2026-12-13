"""Thời tiết giả lập: T theo sin ngày, RH nghịch biến với T, lux nửa sin ban ngày × mây."""
from __future__ import annotations

import numpy as np
import pandas as pd


def simulate_weather(index: pd.DatetimeIndex, wcfg: dict, local_tz: str, rng: np.random.Generator) -> pd.DataFrame:
    local = index.tz_convert(local_tz)
    tau = local.hour.to_numpy() + local.minute.to_numpy() / 60.0
    n = len(index)
    days = (index - index[0]).days.to_numpy()
    n_days = days.max() + 1
    day_offset = rng.normal(0, 1.0, n_days)[days]
    cloud_day = rng.random(n_days) < wcfg["cloud_prob"]
    cloud = np.where(cloud_day[days], rng.uniform(0.2, 0.6, n), rng.uniform(0.85, 1.0, n))
    T = wcfg["t_mean"] + day_offset + wcfg["t_amp"] * np.sin(2 * np.pi * (tau - 9) / 24) + rng.normal(0, 0.3, n)
    sun = np.clip(np.sin(np.pi * (tau - 6) / 12), 0, None)
    lux = wcfg["lux_max"] * sun * cloud + np.abs(rng.normal(0, 5, n))
    rh = np.clip(wcfg["rh_mean"] + wcfg["rh_per_degC"] * (T - wcfg["t_mean"]) + rng.normal(0, 1.5, n), 20, 100)
    return pd.DataFrame({"temp_c": T, "rh_pct": rh, "lux": lux}, index=index)
