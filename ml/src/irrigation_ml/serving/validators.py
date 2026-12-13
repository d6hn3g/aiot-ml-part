from __future__ import annotations

import numpy as np
import pandas as pd

from .. import schema as S
from ..windowing.sliding_window import _rolling_all, observed_columns, segment_position
from .contract import ErrorCode


class PredictionRejected(Exception):
    def __init__(self, code: ErrorCode, detail: str = ""):
        super().__init__(f"{code.value}: {detail}")
        self.code, self.detail = code, detail


def check_raw(tel: pd.DataFrame, required: list[str], now: pd.Timestamp, stale_minutes: float,
              allowed_calibrations: list[str] | None) -> None:
    if tel.empty:
        raise PredictionRejected(ErrorCode.EMPTY_INPUT, "không có số đo")
    missing = [c for c in [S.TIMESTAMP, *required] if c not in tel.columns]
    if missing:
        raise PredictionRejected(ErrorCode.MISSING_COLUMNS, ",".join(missing))
    last = pd.to_datetime(tel[S.TIMESTAMP], utc=True).max()
    age = (now - last).total_seconds() / 60.0
    if age > stale_minutes:
        raise PredictionRejected(ErrorCode.STALE_DATA, f"mốc cuối cũ {age:.1f} phút")
    if allowed_calibrations and S.CALIBRATION_VERSION in tel.columns:
        cur = str(tel.sort_values(S.TIMESTAMP)[S.CALIBRATION_VERSION].iloc[-1])
        if cur not in allowed_calibrations:
            raise PredictionRejected(ErrorCode.CALIBRATION_MISMATCH,
                                     f"{cur} không thuộc {allowed_calibrations}")


def explain_last_row(grid: pd.DataFrame, features: list[str], lookback: int) -> None:
    t = len(grid) - 1
    for oc in observed_columns(grid):
        if not bool(grid[oc].iat[t]):
            raise PredictionRejected(ErrorCode.LAST_SAMPLE_INVALID, oc.replace(S.OBSERVED_SUFFIX, ""))
    seg = grid[S.SEGMENT_ID].to_numpy()
    before, _ = segment_position(seg)
    if seg[t] < 0 or before[t] < lookback:
        if len(grid) <= lookback:
            raise PredictionRejected(ErrorCode.INSUFFICIENT_HISTORY, f"{len(grid)} mốc")
        raise PredictionRejected(ErrorCode.GAP_TOO_LONG, f"đoạn liên tục chỉ có {before[t] + 1} mốc")
    known = (grid[S.IRRIGATION_KNOWN] == 1).to_numpy()
    if not _rolling_all(known, lookback)[t]:
        raise PredictionRejected(ErrorCode.IRRIGATION_UNKNOWN, "tưới không rõ lượng trong cửa sổ")
    raise PredictionRejected(ErrorCode.GAP_TOO_LONG, "đặc trưng thiếu trong cửa sổ")


def check_range(Xs: np.ndarray, features: list[str], max_excursion: float) -> None:
    lo, hi = -max_excursion, 1 + max_excursion
    bad = (Xs < lo) | (Xs > hi)
    if bad.any():
        cols = sorted({features[j] for j in np.argwhere(bad)[:, -1]})
        raise PredictionRejected(ErrorCode.OUT_OF_RANGE, ",".join(cols))
