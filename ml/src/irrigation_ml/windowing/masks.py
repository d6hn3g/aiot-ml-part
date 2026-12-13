"""Mặt nạ đánh giá: natural_drying (tiêu chí chính), irrigated, soak.

Mặt nạ được phép nhìn t+1..t+H vì CHỈ dùng để chia lát báo cáo, không phải đặc trưng.
Cửa sổ `irrigated` KHÔNG được diễn giải là "dự báo nếu không tưới".
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import schema as S


def _any_in_range(flag: np.ndarray, anchors: np.ndarray, start_off: int, end_off: int) -> np.ndarray:
    c = np.concatenate([[0], np.cumsum(flag.astype(int))])
    lo = np.clip(anchors + start_off, 0, len(flag))
    hi = np.clip(anchors + end_off + 1, 0, len(flag))
    return (c[hi] - c[lo]) > 0


def window_masks(grid: pd.DataFrame, anchors: np.ndarray, lookback: int, horizon: int) -> dict[str, np.ndarray]:
    irr = grid[S.HAS_IRRIGATION].to_numpy().astype(bool)
    soak = grid[S.IN_SOAK].to_numpy().astype(bool)
    has_irr = _any_in_range(irr, anchors, -lookback + 1, horizon)
    in_soak = _any_in_range(soak, anchors, -lookback + 1, horizon)
    future_irr = _any_in_range(irr, anchors, 1, horizon)
    input_irr = _any_in_range(irr, anchors, -lookback + 1, 0)
    input_soak = _any_in_range(soak, anchors, -lookback + 1, 0)
    return {
        "future_irrigation": future_irr,          # có tưới trong (t, t+H]: nhãn bị tác động điều khiển
        "input_clean": ~input_irr & ~input_soak,  # đầu vào không có tưới/nghỉ thấm (đánh giá kích hoạt)
        "has_irrigation": has_irr,
        "soak": in_soak,
        "natural_drying": ~has_irr & ~in_soak,
        "irrigated": has_irr,
    }
