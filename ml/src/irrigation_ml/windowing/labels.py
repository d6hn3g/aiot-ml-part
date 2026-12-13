from __future__ import annotations

import numpy as np
import pandas as pd

from .. import schema as S


def make_labels(grid: pd.DataFrame, anchors: np.ndarray, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    """y = sm_pct tại t+H (30 phút), kèm SM_t để tính persistence/delta."""
    sm = grid[S.SM].to_numpy(dtype=float)
    return sm[anchors + horizon], sm[anchors]


def future_min(grid: pd.DataFrame, anchors: np.ndarray, horizon: int) -> np.ndarray:
    """min SM trong (t, t+H] – CHỈ dùng làm nhãn đánh giá quyết định, không phải đặc trưng."""
    sm = grid[S.SM].to_numpy(dtype=float)
    offs = np.arange(1, horizon + 1)
    return np.nanmin(sm[anchors[:, None] + offs[None, :]], axis=1)
