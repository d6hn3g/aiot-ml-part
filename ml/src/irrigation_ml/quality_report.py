"""Báo cáo chất lượng dữ liệu: thiếu, ngoại lai, segment, chu kỳ khô–ướt."""
from __future__ import annotations

import html
import json

import numpy as np
import pandas as pd

from . import schema as S
from .dataset import count_dry_wet_cycles


def zone_quality(grid: pd.DataFrame, cols: list[str], theta_on: float, theta_off: float, rep: dict) -> dict:
    n = len(grid)
    seg = grid[S.SEGMENT_ID]
    lens = seg[seg >= 0].value_counts()
    out = {
        "rows_grid": n,
        "start": grid[S.TIMESTAMP].min().isoformat(), "end": grid[S.TIMESTAMP].max().isoformat(),
        "missing_rate_before_interp": {c: float(1 - grid[f"{c}{S.OBSERVED_SUFFIX}"].mean()) for c in cols},
        "interpolated_cells": {c: int((grid[c].notna() & ~grid[f"{c}{S.OBSERVED_SUFFIX}"]).sum()) for c in cols},
        "rows_outside_segments": int((seg < 0).sum()),
        "n_segments": int(lens.size),
        "segment_len_median": float(lens.median()) if lens.size else 0.0,
        "irrigation_cells": int(grid[S.HAS_IRRIGATION].sum()),
        "irrigation_unknown_cells": int((grid[S.IRRIGATION_KNOWN] == 0).sum()),
        "dry_wet_cycles": count_dry_wet_cycles(grid[S.SM].to_numpy(), theta_on, theta_off),
        "sm_pct_quantiles": {str(q): float(grid[S.SM].quantile(q)) for q in (0.01, 0.25, 0.5, 0.75, 0.99)},
        **{k: v for k, v in rep.items()},
    }
    return out


def to_html(report: dict, title: str) -> str:
    body = html.escape(json.dumps(report, indent=2, ensure_ascii=False, default=str))
    return f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title></head>" \
           f"<body><h1>{html.escape(title)}</h1><pre>{body}</pre></body></html>"
