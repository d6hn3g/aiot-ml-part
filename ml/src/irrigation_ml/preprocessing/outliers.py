"""Ngưỡng vật lý -> NaN + đếm cờ. Áp TRƯỚC nội suy để không nội suy qua mã lỗi."""
from __future__ import annotations

import numpy as np
import pandas as pd


def apply_physical_limits(df: pd.DataFrame, limits: dict[str, list[float]]) -> tuple[pd.DataFrame, dict[str, int]]:
    df = df.copy()
    counts: dict[str, int] = {}
    for col, (lo, hi) in limits.items():
        if col not in df.columns:
            continue
        v = pd.to_numeric(df[col], errors="coerce")
        bad = v.notna() & ((v < lo) | (v > hi))
        counts[col] = int(bad.sum())
        df[col] = v.where(~bad, np.nan)
    return df, counts
