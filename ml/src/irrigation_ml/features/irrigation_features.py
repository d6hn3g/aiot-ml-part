import numpy as np
import pandas as pd

from __future__ import annotations
from .. import schema as S
from ..preprocessing.time_grid import cell_of


def aggregate_irrigation(grid: pd.DataFrame, events: pd.DataFrame | None, freq_minutes: int,
                         tolerance_s: float = 0.0) -> pd.DataFrame:
    """irrigation_ml = tổng water_ml trong ô; ô có tưới mà water_ml=null -> irrigation_known=0."""
    grid = grid.copy()
    grid[S.IRRIGATION_ML] = 0.0
    grid[S.IRRIGATION_KNOWN] = 1
    grid[S.IRRIGATION_EVENTS] = 0
    if events is None or events.empty:
        return grid
    ev = events.copy()
    ev[S.TIMESTAMP] = pd.to_datetime(ev[S.TIMESTAMP], utc=True, errors="coerce")
    ev = ev.dropna(subset=[S.TIMESTAMP])
    ev["_cell"] = cell_of(ev[S.TIMESTAMP], freq_minutes, tolerance_s)
    g = ev.groupby("_cell")
    ml = g[S.WATER_ML].sum(min_count=1)
    unknown = g[S.WATER_ML].apply(lambda s: s.isna().any())
    count = g.size()
    idx = pd.Index(grid[S.TIMESTAMP])
    pos = idx.get_indexer(ml.index)
    m = pos >= 0
    grid.loc[pos[m], S.IRRIGATION_ML] = ml.to_numpy()[m]
    grid.loc[pos[m], S.IRRIGATION_KNOWN] = np.where(unknown.to_numpy()[m], 0, 1)
    grid.loc[pos[m], S.IRRIGATION_EVENTS] = count.to_numpy()[m]
    grid[S.IRRIGATION_ML] = grid[S.IRRIGATION_ML].fillna(0.0)  # ô không rõ lượng: 0 + known=0
    return grid


def add_irrigation_features(grid: pd.DataFrame, cap_minutes: float, soak_minutes: float,
                            freq_minutes: int) -> pd.DataFrame:
    """minutes_since_irrigation (trần cap), in_soak, cờ ô có tưới."""
    grid = grid.copy()
    irrigated = (grid[S.IRRIGATION_EVENTS] > 0).to_numpy()
    n = len(grid)
    since = np.full(n, np.nan)
    last = None
    for i in range(n):
        if irrigated[i]:
            last = i
        if last is not None:
            since[i] = (i - last) * freq_minutes
    grid[S.IN_SOAK] = (~np.isnan(since)) & (since <= soak_minutes)
    grid[S.MINUTES_SINCE_IRR] = np.minimum(np.nan_to_num(since, nan=cap_minutes), cap_minutes)
    grid[S.HAS_IRRIGATION] = irrigated
    return grid
