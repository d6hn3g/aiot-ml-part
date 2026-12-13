"""Nội suy khoảng thiếu <= max_gap mẫu; khoảng dài hơn để NaN -> điểm ngắt chuỗi.

Chỉ nội suy khoảng có điểm thật ở CẢ HAI phía. Mốc cuối t thiếu thì không thể nội suy
(không có điểm phải) -> Predictor từ chối, đúng như lúc huấn luyện.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def nan_runs(x: np.ndarray) -> list[tuple[int, int]]:
    """Các đoạn NaN liên tiếp [start, end) ."""
    isn = np.isnan(x)
    runs, i, n = [], 0, len(x)
    while i < n:
        if isn[i]:
            j = i
            while j < n and isn[j]:
                j += 1
            runs.append((i, j))
            i = j
        else:
            i += 1
    return runs


def interpolate_limited(values: pd.Series | np.ndarray, max_gap: int) -> tuple[np.ndarray, np.ndarray]:
    """Trả (giá trị sau nội suy, mặt nạ observed). Khoảng > max_gap giữ nguyên NaN."""
    x = np.asarray(values, dtype=float).copy()
    observed = ~np.isnan(x)
    n = len(x)
    for s, e in nan_runs(x):
        length = e - s
        if s == 0 or e >= n or length > max_gap:
            continue
        left, right = x[s - 1], x[e]
        steps = np.arange(1, length + 1) / (length + 1)
        x[s:e] = left + (right - left) * steps
    return x, observed


def fill_columns(grid: pd.DataFrame, columns: list[str], max_gap: int) -> pd.DataFrame:
    grid = grid.copy()
    for col in columns:
        if col not in grid.columns:
            continue
        filled, obs = interpolate_limited(grid[col].to_numpy(), max_gap)
        grid[col] = filled
        grid[f"{col}_observed"] = obs
    return grid
