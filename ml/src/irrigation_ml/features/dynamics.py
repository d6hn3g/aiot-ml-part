import numpy as np
import pandas as pd

from __future__ import annotations
from .. import schema as S


def _shift_in_segment(grid: pd.DataFrame, col: str, k: int) -> pd.Series:
    seg = grid[S.SEGMENT_ID]
    shifted = grid[col].shift(k)
    same = (seg.shift(k) == seg) & (seg >= 0)
    return shifted.where(same, np.nan)


def add_dynamics(grid: pd.DataFrame, n_lags: int = 5) -> pd.DataFrame:
    grid = grid.copy()
    grid[S.DELTA_SM] = grid[S.SM] - _shift_in_segment(grid, S.SM, 1)
    for k in range(1, n_lags + 1):
        grid[f"sm_lag_{k}"] = _shift_in_segment(grid, S.SM, k)
    return grid
