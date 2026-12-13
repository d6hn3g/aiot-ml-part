"""Dựng lưới theo vùng, chia theo thời gian, fit scaler trên Train, tạo cửa sổ."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import schema as S
from .preprocessing.pipeline import prepare_grid
from .scaling.scaler import MinMaxScaler
from .splitting.time_split import SplitRanges, assert_windows_inside, time_split
from .utils.config import resolve_features
from .windowing.sliding_window import WindowSet, build_windows

SPLITS = ("train", "val", "test")


def build_zone_grids(telemetry: pd.DataFrame, events: pd.DataFrame | None, cfg: dict,
                     exclude_phases: bool = True) -> tuple[dict[str, pd.DataFrame], dict]:
    grids, reports = {}, {}
    for zone, tel in telemetry.groupby(S.ZONE_ID, sort=True):
        ev = None
        if events is not None and len(events):
            ev = events[events[S.ZONE_ID] == zone]
        rep: dict = {}
        g = prepare_grid(tel, ev, cfg, exclude_phases=exclude_phases, report=rep)
        g[S.ZONE_ID] = zone
        grids[str(zone)] = g
        reports[str(zone)] = rep
    return grids, reports


def split_ranges(grids: dict[str, pd.DataFrame], cfg: dict) -> dict[str, SplitRanges]:
    sc = cfg["split"]
    return {z: time_split(len(g), float(sc["train"]), float(sc["val"]), int(sc["gap_steps"]))
            for z, g in grids.items()}


def all_feature_columns(cfg: dict) -> list[str]:
    cols: list[str] = []
    for m in ("lstm", "rf"):
        for f in resolve_features(cfg, m):
            if f not in cols:
                cols.append(f)
    return cols


def fit_scaler(grids: dict[str, pd.DataFrame], ranges: dict[str, SplitRanges], columns: list[str]) -> MinMaxScaler:
    """Chỉ dùng các dòng thuộc Train (thuộc segment hợp lệ). Val/Test không chạm tới scaler."""
    parts = []
    for z, g in grids.items():
        lo, hi = ranges[z].train
        part = g.iloc[lo:hi]
        parts.append(part[part[S.SEGMENT_ID] >= 0][columns])
    return MinMaxScaler().fit(pd.concat(parts), columns)


def make_windows(grids: dict[str, pd.DataFrame], ranges: dict[str, SplitRanges], features: list[str],
                 cfg: dict) -> dict[str, WindowSet]:
    """Cửa sổ ĐẦY ĐỦ cho từng tập (dùng để đánh giá, kèm mặt nạ lát cắt)."""
    L, H = int(cfg["windows"]["lookback"]), int(cfg["windows"]["horizon"])
    out = {}
    for split in SPLITS:
        sets = []
        for z, g in grids.items():
            rng = getattr(ranges[z], split)
            ws = build_windows(g, features, L, H, lo=rng[0], hi=rng[1])
            assert_windows_inside(ws.t_index, rng, L, H)
            sets.append(ws)
        out[split] = WindowSet.concat(sets)
    return out


@dataclass
class PreparedData:
    grids: dict[str, pd.DataFrame]
    ranges: dict[str, SplitRanges]
    scaler: MinMaxScaler
    quality: dict


def prepare(telemetry: pd.DataFrame, events: pd.DataFrame | None, cfg: dict) -> PreparedData:
    grids, rep = build_zone_grids(telemetry, events, cfg)
    ranges = split_ranges(grids, cfg)
    scaler = fit_scaler(grids, ranges, all_feature_columns(cfg))
    return PreparedData(grids, ranges, scaler, rep)


def count_dry_wet_cycles(sm: np.ndarray, theta_on: float, theta_off: float) -> int:
    """Số chu kỳ khô–ướt: số lần SM đi từ >= theta_off xuống <= theta_on rồi lên lại >= theta_off."""
    state, cycles = "wet", 0
    for v in sm:
        if np.isnan(v):
            continue
        if state == "wet" and v <= theta_on:
            state = "dry"
        elif state == "dry" and v >= theta_off:
            state, cycles = "wet", cycles + 1
    return cycles


def fit_subset(ws: WindowSet, cfg: dict) -> WindowSet:
    """Tập dùng để HỌC và CHỌN mô hình: bỏ cửa sổ có tưới trong (t, t+H].

    Nhãn của các cửa sổ đó chứa tác động của lệnh tưới phát SAU thời điểm t (do luật ngưỡng
    đang chạy quyết định), nên mô hình sẽ học bắt chước bộ điều khiển thay vì động học đất.
    Bỏ chúng định nghĩa đúng bài toán: "SM sau 30 phút nếu không tưới thêm". Tưới ĐÃ xảy ra
    trong quá khứ vẫn giữ (là đặc trưng irrigation_ml). Đánh giá vẫn báo cáo đủ mọi lát cắt.
    """
    if not cfg["windows"].get("fit_exclude_future_irrigation", True):
        return ws
    return ws.subset(~ws.masks["future_irrigation"])
