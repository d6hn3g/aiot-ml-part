"""Kiểm tra chất lượng trên lưới: bước nhảy phi vật lý, flat-line; ánh xạ cờ server.

Mọi quy tắc ở đây chỉ nhìn QUÁ KHỨ (mốc t so với t-1, t-K+1..t) để khi suy luận trên
lịch sử bị cắt ở t vẫn cho đúng kết quả như lúc huấn luyện.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import schema as S


def mask_invalid_server_flags(df: pd.DataFrame) -> pd.DataFrame:
    """sensor_flag != VALID -> sm_pct = NaN (SEN0193 lỗi hoặc STEP_ANOMALY phía server)."""
    if S.SENSOR_FLAG not in df.columns:
        return df
    df = df.copy()
    q = df[S.SENSOR_FLAG].map(S.map_sensor_flag)
    df.loc[q != S.QualityFlag.GOOD.value, S.SM] = np.nan
    return df


def step_anomaly(sm: np.ndarray, irrigated: np.ndarray, limit: float) -> np.ndarray:
    """|SM_t - SM_{t-1}| > limit giữa 2 mốc liền kề, không có tưới ở ô t -> đánh dấu t."""
    sm = sm.astype(float).copy()
    bad = np.zeros(len(sm), dtype=bool)
    for i in range(1, len(sm)):
        a, b = sm[i - 1], sm[i]
        if np.isnan(a) or np.isnan(b) or irrigated[i]:
            continue
        if abs(b - a) > limit:
            bad[i] = True
            sm[i] = np.nan  # so mốc kế tiếp với NaN -> không lan cờ sang điểm hồi phục
    return bad


def flatline(sm: pd.Series, k: int, tol: float) -> np.ndarray:
    """Mốc t bị đánh dấu nếu k mốc t-k+1..t đều có số và gần như bằng nhau."""
    r = sm.rolling(k, min_periods=k)
    rng = r.max() - r.min()
    return (rng <= tol).fillna(False).to_numpy()


def apply_grid_quality(grid: pd.DataFrame, qcfg: dict) -> tuple[pd.DataFrame, dict[str, int]]:
    grid = grid.copy()
    irrigated = (grid.get(S.IRRIGATION_ML, pd.Series(0, index=grid.index)).fillna(0) > 0) | (
        grid.get(S.IRRIGATION_KNOWN, pd.Series(1, index=grid.index)) == 0)
    step_bad = step_anomaly(grid[S.SM].to_numpy(), irrigated.to_numpy(), float(qcfg["step_anomaly"]))
    grid.loc[step_bad, S.SM] = np.nan
    flat_bad = flatline(grid[S.SM], int(qcfg["flatline_k"]), float(qcfg["flatline_tol"]))
    grid.loc[flat_bad, S.SM] = np.nan
    grid[S.QUALITY_FLAG] = np.where(grid[S.SM].notna(), S.QualityFlag.GOOD.value, S.QualityFlag.INVALID.value)
    return grid, {"step_anomaly": int(step_bad.sum()), "flatline": int(flat_bad.sum())}
