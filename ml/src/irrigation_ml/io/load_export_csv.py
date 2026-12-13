"""Đọc CSV xuất từ server: telemetry.csv và irrigations.csv (ISO 8601 'Z', ô trống = thiếu)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .. import schema as S

TELEMETRY_RENAME = {"measured_at": S.TIMESTAMP, "ts": S.TIMESTAMP}
IRRIGATION_RENAME = {"finished_at": S.TIMESTAMP, "ts": S.TIMESTAMP, "issued_at": "issued_at"}


def _to_ts(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s):
        return pd.to_datetime(s, unit="s", utc=True, errors="coerce")
    return pd.to_datetime(s, utc=True, errors="coerce", format="ISO8601")


def load_telemetry(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path).rename(columns=TELEMETRY_RENAME)
    df[S.TIMESTAMP] = _to_ts(df[S.TIMESTAMP])
    df = df.dropna(subset=[S.TIMESTAMP])        # measured_at NULL -> bỏ dòng
    for c in [S.SM, S.TEMP, S.RH, S.LUX]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def load_irrigations(path: str | Path | None) -> pd.DataFrame:
    cols = [S.ZONE_ID, S.TIMESTAMP, S.WATER_ML, S.OUTCOME]
    if path is None or not Path(path).exists():
        return pd.DataFrame(columns=cols)
    df = pd.read_csv(path).rename(columns=IRRIGATION_RENAME)
    df[S.TIMESTAMP] = _to_ts(df[S.TIMESTAMP])
    df[S.WATER_ML] = pd.to_numeric(df[S.WATER_ML], errors="coerce")
    if S.OUTCOME in df.columns:   # chỉ lần tưới đã chạy (COMPLETED/ABORTED); STOP riêng không có dòng
        df = df[df[S.OUTCOME].isin(["COMPLETED", "ABORTED", "TIMEOUT"]) | df[S.OUTCOME].isna()]
    return df.dropna(subset=[S.TIMESTAMP]).reset_index(drop=True)


def load_export(telemetry_csv, irrigations_csv=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    return load_telemetry(telemetry_csv), load_irrigations(irrigations_csv)
