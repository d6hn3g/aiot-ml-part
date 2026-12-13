"""Tiền xử lý MỘT NGUỒN DUY NHẤT cho cả huấn luyện (make_dataset) và suy luận (Predictor).

raw telemetry + nhật ký tưới -> lưới 5 phút -> ngưỡng vật lý -> cờ chất lượng ->
nội suy <= 2 mẫu -> segment -> đặc trưng.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import schema as S
from ..features.builder import build_features
from ..features.irrigation_features import add_irrigation_features, aggregate_irrigation
from .gaps import fill_columns
from .outliers import apply_physical_limits
from .quality import apply_grid_quality, mask_invalid_server_flags
from .segments import assign_segments
from .time_grid import to_grid


def base_columns(cfg: dict) -> list[str]:
    """Cột cảm biến mà mô hình cần (SM + môi trường + cột ánh sáng đang dùng)."""
    return [S.SM, S.TEMP, S.RH, cfg["features"].get("light_column", "lux")]


def prepare_grid(
    telemetry: pd.DataFrame,
    events: pd.DataFrame | None,
    cfg: dict,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
    exclude_phases: bool = False,
    report: dict | None = None,
) -> pd.DataFrame:
    """Dựng lưới đặc trưng cho MỘT vùng (telemetry/events đã lọc theo zone)."""
    dcfg, qcfg, wcfg = cfg["data"], cfg["quality"], cfg["windows"]
    freq = int(dcfg["grid_freq_minutes"])
    cols = base_columns(cfg)

    tel = mask_invalid_server_flags(telemetry)
    tel, phys_counts = apply_physical_limits(tel, qcfg["physical_limits"])
    tol = float(dcfg.get("grid_tolerance_seconds", 0))
    grid = to_grid(tel, cols, freq, dcfg.get("aggregation", {}), int(dcfg.get("min_samples_per_cell", 1)),
                   tolerance_s=tol, start=start, end=end)
    for c in cols:
        if c not in grid.columns:
            grid[c] = np.nan
    grid = aggregate_irrigation(grid, events, freq, tol)
    grid, q_counts = apply_grid_quality(grid, qcfg)
    grid = fill_columns(grid, cols, int(qcfg["max_gap_interp"]))
    exclude = None
    if exclude_phases and S.RUN_PHASE in grid.columns:
        exclude = grid[S.RUN_PHASE].isin(S.EXCLUDED_PHASES).to_numpy()
    grid = assign_segments(grid, cols, exclude)
    grid = add_irrigation_features(grid, float(cfg["features"]["minutes_since_irrigation_cap"]),
                                   float(wcfg["soak_minutes"]), freq)
    grid = build_features(grid, cfg)
    if report is not None:
        report.update({"physical_outliers": phys_counts, **q_counts})
    return grid
