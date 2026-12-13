"""Chèn lỗi có chủ đích; cột injected_fault chỉ để kiểm thử, KHÔNG đưa vào đặc trưng."""
from __future__ import annotations

import numpy as np
import pandas as pd


def inject_faults(df: pd.DataFrame, fcfg: dict, rng: np.random.Generator) -> pd.DataFrame:
    df = df.copy()
    n = len(df)
    df["injected_fault"] = ""
    drop = np.zeros(n, bool)
    for i in np.flatnonzero(rng.random(n) < fcfg["missing_short_rate"]):
        drop[i:i + rng.integers(1, 3)] = True
    for i in np.flatnonzero(rng.random(n) < fcfg["missing_long_rate"]):
        drop[i:i + rng.integers(3, 31)] = True
    df.loc[drop, "injected_fault"] = "missing"
    # SEN0193 lỗi phía nút -> null + SENSOR_FAULT (như firmware gửi)
    out = rng.random(n) < fcfg["outlier_rate"]
    df.loc[out, "sm_pct"] = np.nan
    df.loc[out, "sensor_flag"] = "SENSOR_FAULT"
    df.loc[out, "injected_fault"] = "sensor_fault"
    # lỗi môi trường lọt qua với cờ VALID (85 °C, -127 °C) -> ml/ phải bắt bằng ngưỡng vật lý
    env = rng.random(n) < fcfg["env_fault_rate"]
    df.loc[env, "temp_c"] = rng.choice([85.0, -127.0], env.sum())
    df.loc[env, "injected_fault"] = "env_code"
    for _ in range(int(fcfg["flatline_events"])):
        i = int(rng.integers(100, n - 100))
        df.loc[df.index[i:i + 40], "sm_pct"] = df["sm_pct"].iloc[i]
        df.loc[df.index[i:i + 40], "injected_fault"] = "flatline"
    for _ in range(int(fcfg["step_events"])):
        i = int(rng.integers(100, n - 100))
        df.loc[df.index[i], "sm_pct"] = min(100.0, df["sm_pct"].iloc[i] + 25)
        df.loc[df.index[i], "injected_fault"] = "step"
    df["buffered"] = rng.random(n) < fcfg["late_buffered_rate"]
    df = df[~drop]
    dup = df[rng.random(len(df)) < fcfg["duplicate_rate"]].copy()
    dup["injected_fault"] = "duplicate"
    return pd.concat([df, dup]).sort_values(["measured_at", "seq"]).reset_index(drop=True)
