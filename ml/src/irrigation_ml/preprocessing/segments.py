"""Gán segment_id cho các đoạn liên tục (mọi cột bắt buộc có số sau nội suy)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import schema as S


def assign_segments(grid: pd.DataFrame, required: list[str], exclude: np.ndarray | None = None) -> pd.DataFrame:
    grid = grid.copy()
    ok = np.ones(len(grid), dtype=bool)
    for col in required:
        ok &= grid[col].notna().to_numpy()
    if exclude is not None:
        ok &= ~exclude
    # đổi calibration_version -> bắt buộc ngắt chuỗi (dữ liệu trước/sau phải tách được)
    cal_change = np.zeros(len(grid), dtype=bool)
    if S.CALIBRATION_VERSION in grid.columns:
        cal = grid[S.CALIBRATION_VERSION].astype(str).to_numpy()
        cal_change[1:] = cal[1:] != cal[:-1]
    start = ok & (np.r_[True, ~ok[:-1]] | cal_change)
    seg = np.cumsum(start) - 1
    grid[S.SEGMENT_ID] = np.where(ok, seg, -1).astype(int)
    return grid
