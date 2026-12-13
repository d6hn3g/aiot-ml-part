import pandas as pd

from __future__ import annotations
from .dynamics import add_dynamics
from .time_features import add_time_features


def build_features(grid: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    grid = add_time_features(grid, cfg["data"]["local_tz"])
    grid = add_dynamics(grid)
    return grid
