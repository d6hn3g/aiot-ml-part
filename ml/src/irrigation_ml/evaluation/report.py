"""Gom toàn bộ chỉ số cho một tập (val hoặc test)."""
from __future__ import annotations

import numpy as np

from ..decision.hysteresis import HysteresisPolicy
from ..windowing.sliding_window import WindowSet
from .bands import by_band
from .decision_metrics import onset_lead_time, trigger_metrics
from .metrics import regression_metrics
from .slices import by_hour, by_mask


def evaluate_windows(ws: WindowSet, yhat: np.ndarray, cfg: dict) -> dict:
    ecfg = cfg["eval"]
    y, base = ws.y, ws.sm_t
    policy = HysteresisPolicy.from_config(ecfg)
    return {
        "overall": regression_metrics(y, yhat, base),
        "slices": by_mask(y, yhat, base, ws.masks),
        "bands": by_band(y, yhat, base, ws.sm_t, ecfg["bands"], ecfg.get("near_threshold")),
        "hours": by_hour(y, yhat, base, ws.timestamp, cfg["data"]["local_tz"], ecfg["hour_bins"]),
        "decision_trigger": trigger_metrics(ws.y_min, yhat, ws.sm_t, policy, ws.masks["input_clean"]),
        "decision_onset": onset_lead_time(ws.sm_t, yhat, ws.segment_id, ws.zone_id, ws.t_index, policy,
                                          int(cfg["data"]["grid_freq_minutes"])),
    }
