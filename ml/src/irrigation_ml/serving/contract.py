"""Kiểu dữ liệu giữa server và Predictor."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any

import pandas as pd


class ErrorCode(str, Enum):
    MISSING_COLUMNS = "MISSING_COLUMNS"
    EMPTY_INPUT = "EMPTY_INPUT"
    STALE_DATA = "STALE_DATA"
    CALIBRATION_MISMATCH = "CALIBRATION_MISMATCH"
    IN_SOAK = "IN_SOAK"
    LAST_SAMPLE_INVALID = "LAST_SAMPLE_INVALID"      # mốc t thiếu/lỗi (không được nội suy)
    GAP_TOO_LONG = "GAP_TOO_LONG"                    # cửa sổ bị ngắt (> max_gap_interp)
    INSUFFICIENT_HISTORY = "INSUFFICIENT_HISTORY"
    IRRIGATION_UNKNOWN = "IRRIGATION_UNKNOWN"        # có tưới không rõ lượng trong cửa sổ
    OUT_OF_RANGE = "OUT_OF_RANGE"                    # xa dải dữ liệu Train
    MODEL_ERROR = "MODEL_ERROR"


@dataclass
class InputWindow:
    """Lịch sử gần nhất của MỘT vùng, lấy từ measurements_processed + irrigation_events.

    telemetry: các cột timestamp (measured_at, UTC), sm_pct, temp_c, rh_pct, lux|light_pct,
               sensor_flag, calibration_version. Nên gửi >= serving.history_steps mốc.
    irrigations: timestamp (finished_at), water_ml (NULL nếu cân lỗi) – các lần tưới trong
               ít nhất `minutes_since_irrigation_cap` phút gần nhất.
    """
    zone_id: str
    now: datetime
    telemetry: pd.DataFrame | list[dict[str, Any]]
    irrigations: pd.DataFrame | list[dict[str, Any]] | None = None


@dataclass
class PredictionResult:
    ok: bool
    zone_id: str
    model_version: str
    predicted_sm_pct: float | None = None
    input_from: str | None = None
    input_to: str | None = None
    target_at: str | None = None
    error_code: str | None = None
    detail: str | None = None
    latency_ms: float | None = None
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)
