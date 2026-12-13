"""Ánh xạ "IoT-based Smart Irrigation Dataset" (Mendeley 8h6s8y3gz2) -> schema của ml/.

Dataset: 1 phút, 97 ngày, 2 vùng (Keladi = zone_1, Jasmine = zone_2), cột ánh sáng LDR (%)
-> light_pct (KHÔNG phải lux). Không có lượng nước: phút bơm × pump_flow_ml_per_min là
lượng GIẢ ĐỊNH, ghi rõ trong manifest. Nhãn bơm CHỈ dùng để dựng đặc trưng tưới quá khứ
và mặt nạ đánh giá; không lọc/bỏ mẫu dựa trên nhãn bơm.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .. import schema as S
from ..preprocessing.time_grid import cell_of


def _parse_ts(s: pd.Series, unit: str | None, tz: str) -> pd.Series:
    if unit and pd.api.types.is_numeric_dtype(s):
        return pd.to_datetime(s, unit=unit, utc=True, errors="coerce")
    ts = pd.to_datetime(s, errors="coerce")
    if ts.dt.tz is None:
        ts = ts.dt.tz_localize(tz)
    return ts.dt.tz_convert("UTC")


def _minute_clean(df: pd.DataFrame, col: str, limits, step_limit) -> pd.Series:
    v = pd.to_numeric(df[col], errors="coerce")
    if limits:
        v = v.where((v >= limits[0]) & (v <= limits[1]))
    if step_limit:   # nhảy vọt so với phút TRƯỚC (chỉ nhìn quá khứ)
        jump = v.diff().abs() > step_limit
        v = v.where(~jump)
    return v


def load_public(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    pc = cfg["data"]["public"]
    from ..utils.paths import resolve

    raw = pd.read_csv(resolve(pc["path"]))
    raw.columns = [c.strip() for c in raw.columns]
    ts = _parse_ts(raw[pc["timestamp_col"]], pc.get("timestamp_unit"), pc.get("timestamp_tz", "UTC"))
    lim, step = pc.get("minute_limits", {}), pc.get("minute_step_limit", {})
    freq = int(cfg["data"]["grid_freq_minutes"])
    q = float(pc["pump_flow_ml_per_min"])
    tel_parts, ev_parts = [], []
    env = {k: _minute_clean(raw, v, lim.get(k), step.get(k)) for k, v in pc["env"].items()}
    for zone, zc in pc["zones"].items():
        t = pd.DataFrame({S.TIMESTAMP: ts, S.ZONE_ID: zone, S.NODE_ID: f"public_{zone}",
                          S.SM: _minute_clean(raw, zc["sm_pct"], lim.get(S.SM), step.get(S.SM)),
                          **env, S.SENSOR_FLAG: "VALID", S.CALIBRATION_VERSION: "public-v1",
                          S.RULE_VERSION: cfg["data"]["rule_version"], S.RUN_PHASE: "experiment"})
        tel_parts.append(t)
        pump = pd.to_numeric(raw[zc["pump"]], errors="coerce")
        # phút thiếu nhãn: hai phía như nhau -> lấy giá trị đó; khác nhau -> không rõ
        prev, nxt = pump.ffill(), pump.bfill()
        pump = pump.where(pump.notna(), np.where(prev == nxt, prev, np.nan))
        e = pd.DataFrame({S.TIMESTAMP: ts, "pump": pump}).dropna(subset=[S.TIMESTAMP])
        e["_cell"] = cell_of(e[S.TIMESTAMP], freq, float(cfg["data"].get("grid_tolerance_seconds", 0)))
        g = e.groupby("_cell")["pump"]
        on_min = g.apply(lambda s: float((s == 1).sum()))
        unknown = g.apply(lambda s: bool(s.isna().any()))
        min_on = int(pc.get("min_on_minutes_per_cell", 1))
        on_cells = on_min[on_min >= min_on]
        ev = pd.DataFrame({S.TIMESTAMP: on_cells.index, S.ZONE_ID: zone,
                           S.WATER_ML: on_cells.to_numpy() * q, S.OUTCOME: "COMPLETED"})
        unk_cells = unknown[unknown & ~unknown.index.isin(on_cells.index)].index
        # ô có phút không rõ trạng thái bơm nhưng lân cận đang bơm -> lượng nước không rõ
        near_on = unk_cells[np.isin(unk_cells - pd.Timedelta(minutes=freq), on_cells.index)
                            | np.isin(unk_cells + pd.Timedelta(minutes=freq), on_cells.index)]
        ev_unk = pd.DataFrame({S.TIMESTAMP: near_on, S.ZONE_ID: zone, S.WATER_ML: np.nan, S.OUTCOME: "COMPLETED"})
        ev_parts += [ev, ev_unk]
    tel = pd.concat(tel_parts, ignore_index=True)
    events = pd.concat(ev_parts, ignore_index=True).sort_values(S.TIMESTAMP).reset_index(drop=True)
    return tel, events
