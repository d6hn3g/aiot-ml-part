"""Sắp xếp, bỏ trùng, đưa về lưới 5 phút theo GIỜ ĐO (không dùng giờ nhận)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import schema as S

META_COLUMNS = [S.ZONE_ID, S.NODE_ID, S.CALIBRATION_VERSION, S.RULE_VERSION, S.RUN_PHASE]


def ensure_utc(ts: pd.Series) -> pd.Series:
    ts = pd.to_datetime(ts, utc=True, errors="coerce")
    return ts


def sort_dedup(df: pd.DataFrame) -> pd.DataFrame:
    """Bỏ dòng không có giờ đo; sắp theo giờ đo; trùng nhãn thời gian -> giữ bản đầu."""
    df = df.copy()
    df[S.TIMESTAMP] = ensure_utc(df[S.TIMESTAMP])
    df = df.dropna(subset=[S.TIMESTAMP])
    df = df.sort_values(S.TIMESTAMP, kind="mergesort")
    return df.drop_duplicates(subset=[S.TIMESTAMP], keep="first").reset_index(drop=True)


def cell_of(ts: pd.Series, freq_minutes: int, tolerance_s: float = 0.0) -> pd.Series:
    """Ô lưới gán nhãn MÉP PHẢI: số đo lúc 10:01..10:05 thuộc ô 10:05.

    Nhờ vậy ô t chỉ chứa thông tin <= t (+ dung sai vài giây của mốc đo, ví dụ bản đo
    "mốc 10:00" thực tế đọc lúc 10:00:04 vẫn thuộc ô 10:00).
    """
    return (ts - pd.Timedelta(seconds=tolerance_s)).dt.ceil(f"{freq_minutes}min")


def to_grid(
    df: pd.DataFrame,
    value_columns: list[str],
    freq_minutes: int,
    aggregation: dict[str, str],
    min_samples_per_cell: int = 1,
    tolerance_s: float = 0.0,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Gộp số đo vào lưới đều; ô không có số đo -> NaN (không điền 0, không chép số cũ)."""
    df = sort_dedup(df)
    if df.empty:
        raise ValueError("Không có số đo nào có giờ đo hợp lệ")
    df["_cell"] = cell_of(df[S.TIMESTAMP], freq_minutes, tolerance_s)
    g = df.groupby("_cell", sort=True)
    out = {}
    for col in value_columns:
        if col not in df.columns:
            continue
        how = aggregation.get(col, "mean")
        vals = g[col].agg(how)
        cnt = g[col].count()
        vals[cnt < min_samples_per_cell] = np.nan
        out[col] = vals
    for col in META_COLUMNS:
        if col in df.columns:
            out[col] = g[col].last()
    grid = pd.DataFrame(out)
    lo = start if start is not None else grid.index.min()
    hi = end if end is not None else grid.index.max()
    full = pd.date_range(lo, hi, freq=f"{freq_minutes}min", tz="UTC")
    grid = grid.reindex(full)
    grid.index.name = S.TIMESTAMP
    meta = [c for c in META_COLUMNS if c in grid.columns]
    if meta:  # siêu dữ liệu (không phải số đo) được phép mang theo
        grid[meta] = grid[meta].ffill().bfill()
    return grid.reset_index()
