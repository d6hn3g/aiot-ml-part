from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from .. import schema as S
from ..preprocessing.pipeline import base_columns, prepare_grid
from ..windowing.sliding_window import gather_inputs, input_valid_mask
from .artifact import load_bundle
from .contract import ErrorCode, InputWindow, PredictionResult
from .validators import PredictionRejected, check_range, check_raw, explain_last_row


def _frame(x) -> pd.DataFrame:
    if x is None:
        return pd.DataFrame(columns=[S.TIMESTAMP, S.WATER_ML])
    df = x.copy() if isinstance(x, pd.DataFrame) else pd.DataFrame(list(x))
    if "measured_at" in df.columns and S.TIMESTAMP not in df.columns:
        df = df.rename(columns={"measured_at": S.TIMESTAMP})
    if "finished_at" in df.columns and S.TIMESTAMP not in df.columns:
        df = df.rename(columns={"finished_at": S.TIMESTAMP})
    if S.TIMESTAMP in df.columns:
        ts = df[S.TIMESTAMP]
        df[S.TIMESTAMP] = (pd.to_datetime(ts, unit="s", utc=True) if pd.api.types.is_numeric_dtype(ts)
                           else pd.to_datetime(ts, utc=True))
    return df


class Predictor:
    def __init__(self, model, feats: dict, cfg: dict, metadata: dict):
        self.model, self.cfg, self.metadata = model, cfg, metadata
        self.features = feats["features"]
        self.lookback, self.horizon = int(feats["lookback"]), int(feats["horizon"])
        self.freq = int(cfg["data"]["grid_freq_minutes"])
        self.model_version = metadata.get("model_version", "unknown")
        self.allowed_cal = metadata.get("calibration_versions") or None
        self.cal_by_zone = metadata.get("calibration_by_zone") or {}

    @classmethod
    def load(cls, path: str | Path) -> "Predictor":
        model, feats, cfg, meta = load_bundle(path)
        return cls(model, feats, cfg, meta)

    def build_grid(self, window: InputWindow) -> pd.DataFrame:
        tel = _frame(window.telemetry)
        if S.SENSOR_FLAG not in tel.columns:
            tel[S.SENSOR_FLAG] = "VALID"
        check_raw(tel, base_columns(self.cfg), pd.Timestamp(window.now).tz_convert("UTC")
                  if pd.Timestamp(window.now).tzinfo else pd.Timestamp(window.now, tz="UTC"),
                  float(self.cfg["serving"]["stale_minutes"]),
                  self.cal_by_zone.get(window.zone_id, self.allowed_cal))
        ev = _frame(window.irrigations)
        if S.WATER_ML not in ev.columns:
            ev[S.WATER_ML] = np.nan
        return prepare_grid(tel, ev, self.cfg)

    def predict(self, window: InputWindow) -> PredictionResult:
        t0 = time.perf_counter()
        res = PredictionResult(ok=False, zone_id=window.zone_id, model_version=self.model_version)
        try:
            grid = self.build_grid(window)
            t = len(grid) - 1
            if bool(grid[S.IN_SOAK].iat[t]):
                raise PredictionRejected(ErrorCode.IN_SOAK, "đang trong khoảng nghỉ thấm")
            if not input_valid_mask(grid, self.features, self.lookback)[t]:
                explain_last_row(grid, self.features, self.lookback)
            X = gather_inputs(grid, self.features, np.array([t]), self.lookback)
            check_range(self.model.scaler.transform(X, self.features), self.features,
                        float(self.cfg["serving"].get("max_scaled_excursion", 0.5)))
            yhat = float(self.model.predict(X)[0])
            ts = grid[S.TIMESTAMP]
            res.ok, res.predicted_sm_pct = True, yhat
            res.input_from = ts.iat[t - self.lookback + 1].isoformat()
            res.input_to = ts.iat[t].isoformat()
            res.target_at = (ts.iat[t] + pd.Timedelta(minutes=self.freq * self.horizon)).isoformat()
        except PredictionRejected as e:
            res.error_code, res.detail = e.code.value, e.detail
        except Exception as e:  # lỗi mô hình -> server dùng fallback
            res.error_code, res.detail = ErrorCode.MODEL_ERROR.value, repr(e)
        res.latency_ms = (time.perf_counter() - t0) * 1000
        return res
