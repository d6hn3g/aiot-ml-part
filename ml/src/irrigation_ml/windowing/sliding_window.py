"""Cửa sổ trượt L=6, H=6 trong từng segment.

Một mẫu neo tại t (mốc cuối của đầu vào) chỉ hợp lệ khi:
  * t−L+1 … t+H cùng một segment (không vắt qua điểm ngắt);
  * mọi đặc trưng ở t−L+1 … t có số;
  * mọi cột cảm biến ở mốc t là số đo THẬT (không phải nội suy – nội suy ở t sẽ cần điểm t+1);
  * SM ở t+H là số đo thật (nhãn không được nội suy);
  * không ô nào trong t−L+1 … t+H có tưới mà không rõ lượng.
`input_valid_mask` dùng CHUNG cho Predictor (phần đầu vào), nên luật train và serve giống hệt.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .. import schema as S


def _rolling_all(ok: np.ndarray, width: int) -> np.ndarray:
    """out[i] = all(ok[i-width+1 .. i]); False nếu không đủ phần tử."""
    c = np.concatenate([[0], np.cumsum(~ok)])
    out = np.zeros(len(ok), dtype=bool)
    if width <= len(ok):
        out[width - 1:] = (c[width:] - c[:-width]) == 0
    return out


def _future_all(ok: np.ndarray, width: int) -> np.ndarray:
    """out[i] = all(ok[i+1 .. i+width])."""
    if width == 0:
        return np.ones(len(ok), dtype=bool)
    back = _rolling_all(ok, width)
    out = np.zeros(len(ok), dtype=bool)
    out[:-width] = back[width:]
    return out


def segment_position(seg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(số mốc trước t trong cùng segment, số mốc sau t trong cùng segment)."""
    n = len(seg)
    before = np.zeros(n, dtype=int)
    after = np.zeros(n, dtype=int)
    for i in range(1, n):
        if seg[i] >= 0 and seg[i] == seg[i - 1]:
            before[i] = before[i - 1] + 1
    for i in range(n - 2, -1, -1):
        if seg[i] >= 0 and seg[i] == seg[i + 1]:
            after[i] = after[i + 1] + 1
    return before, after


def observed_columns(grid: pd.DataFrame) -> list[str]:
    return [c for c in grid.columns if c.endswith(S.OBSERVED_SUFFIX)]


def input_valid_mask(grid: pd.DataFrame, features: list[str], lookback: int) -> np.ndarray:
    """Điều kiện phía ĐẦU VÀO (dùng cho cả huấn luyện và suy luận)."""
    seg = grid[S.SEGMENT_ID].to_numpy()
    before, _ = segment_position(seg)
    ok = (seg >= 0) & (before >= lookback - 1)
    feat_ok = grid[features].notna().all(axis=1).to_numpy()
    ok &= _rolling_all(feat_ok, lookback)
    for oc in observed_columns(grid):
        ok &= grid[oc].to_numpy().astype(bool)          # mốc t là số đo thật
    known = (grid[S.IRRIGATION_KNOWN] == 1).to_numpy()
    ok &= _rolling_all(known, lookback)
    return ok


def anchor_mask(grid: pd.DataFrame, features: list[str], lookback: int, horizon: int,
                lo: int = 0, hi: int | None = None) -> np.ndarray:
    """Neo hợp lệ cho huấn luyện/đánh giá, toàn bộ cửa sổ nằm trong [lo, hi)."""
    n = len(grid)
    hi = n if hi is None else hi
    ok = input_valid_mask(grid, features, lookback)
    seg = grid[S.SEGMENT_ID].to_numpy()
    _, after = segment_position(seg)
    ok &= after >= horizon
    sm_obs = grid[S.SM + S.OBSERVED_SUFFIX].to_numpy().astype(bool)
    target_obs = np.zeros(n, dtype=bool)
    target_obs[: n - horizon] = sm_obs[horizon:]
    ok &= target_obs
    known = (grid[S.IRRIGATION_KNOWN] == 1).to_numpy()
    ok &= _future_all(known, horizon)
    idx = np.arange(n)
    ok &= (idx - lookback + 1 >= lo) & (idx + horizon < hi)
    return ok


@dataclass
class WindowSet:
    X: np.ndarray                 # (N, L, F) – CHƯA chuẩn hóa
    y: np.ndarray                 # (N,) SM tại t+H, %
    sm_t: np.ndarray              # (N,) SM tại t, %
    t_index: np.ndarray           # chỉ số dòng neo trong grid
    timestamp: np.ndarray         # giờ neo (UTC)
    segment_id: np.ndarray
    zone_id: np.ndarray
    masks: dict[str, np.ndarray] = field(default_factory=dict)
    features: list[str] = field(default_factory=list)
    y_min: np.ndarray | None = None   # min SM đo được trong (t, t+H] – nhãn cho đánh giá kích hoạt

    def __len__(self) -> int:
        return len(self.y)

    def subset(self, m: np.ndarray) -> "WindowSet":
        return WindowSet(self.X[m], self.y[m], self.sm_t[m], self.t_index[m], self.timestamp[m],
                         self.segment_id[m], self.zone_id[m], {k: v[m] for k, v in self.masks.items()},
                         self.features, None if self.y_min is None else self.y_min[m])

    @staticmethod
    def concat(sets: list["WindowSet"]) -> "WindowSet":
        sets = [s for s in sets if s is not None]
        f = sets[0].features
        return WindowSet(
            np.concatenate([s.X for s in sets]), np.concatenate([s.y for s in sets]),
            np.concatenate([s.sm_t for s in sets]), np.concatenate([s.t_index for s in sets]),
            np.concatenate([s.timestamp for s in sets]), np.concatenate([s.segment_id for s in sets]),
            np.concatenate([s.zone_id for s in sets]),
            {k: np.concatenate([s.masks[k] for s in sets]) for k in sets[0].masks}, f,
            None if sets[0].y_min is None else np.concatenate([s.y_min for s in sets]))


def gather_inputs(grid: pd.DataFrame, features: list[str], anchors: np.ndarray, lookback: int) -> np.ndarray:
    F = grid[features].to_numpy(dtype=np.float32)
    offs = np.arange(-lookback + 1, 1)
    return F[anchors[:, None] + offs[None, :]]


def build_windows(grid: pd.DataFrame, features: list[str], lookback: int, horizon: int,
                  lo: int = 0, hi: int | None = None) -> WindowSet:
    from .labels import future_min, make_labels
    from .masks import window_masks

    ok = anchor_mask(grid, features, lookback, horizon, lo, hi)
    anchors = np.flatnonzero(ok)
    X = gather_inputs(grid, features, anchors, lookback)
    y, sm_t = make_labels(grid, anchors, horizon)
    y_min = future_min(grid, anchors, horizon)
    masks = window_masks(grid, anchors, lookback, horizon)
    zone = grid[S.ZONE_ID].to_numpy() if S.ZONE_ID in grid.columns else np.array(["zone"] * len(grid))
    return WindowSet(X, y, sm_t, anchors, grid[S.TIMESTAMP].to_numpy()[anchors],
                     grid[S.SEGMENT_ID].to_numpy()[anchors], zone[anchors], masks, list(features), y_min)
