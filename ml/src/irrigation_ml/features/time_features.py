import numpy as np
import pandas as pd

from __future__ import annotations
from .. import schema as S


def add_time_features(grid: pd.DataFrame, local_tz: str) -> pd.DataFrame:
    grid = grid.copy()
    local = grid[S.TIMESTAMP].dt.tz_convert(local_tz)
    frac = local.dt.hour + local.dt.minute / 60.0
    grid[S.HOUR] = local.dt.hour.astype(int)
    grid[S.HOUR_SIN] = np.sin(2 * np.pi * frac / 24.0)
    grid[S.HOUR_COS] = np.cos(2 * np.pi * frac / 24.0)
    return grid
