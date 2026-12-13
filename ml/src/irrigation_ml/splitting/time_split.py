"""Chia theo thời gian 70/15/15 với khoảng đệm gap = L+H−1 mốc giữa các tập."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SplitRanges:
    train: tuple[int, int]
    val: tuple[int, int]
    test: tuple[int, int]
    gap: int

    def as_dict(self) -> dict:
        return {"train": list(self.train), "val": list(self.val), "test": list(self.test), "gap": self.gap}


def time_split(n: int, train: float, val: float, gap: int) -> SplitRanges:
    """Khoảng chỉ số dòng nửa mở [lo, hi) trên lưới đã sắp theo thời gian."""
    a = int(round(n * train))
    b = int(round(n * (train + val)))
    r = SplitRanges((0, a), (a + gap, b), (b + gap, n), gap)
    check_no_overlap(r)
    return r


def check_no_overlap(r: SplitRanges) -> None:
    if not (r.train[1] + r.gap <= r.val[0] and r.val[1] + r.gap <= r.test[0]):
        raise AssertionError(f"Các tập chồng lấn hoặc thiếu khoảng đệm: {r}")
    if r.val[0] >= r.val[1] or r.test[0] >= r.test[1]:
        raise AssertionError(f"Tập rỗng sau khi trừ khoảng đệm: {r}")


def assert_windows_inside(t_index: np.ndarray, rng: tuple[int, int], lookback: int, horizon: int) -> None:
    """Không mẫu nào vắt qua ranh giới tập."""
    if len(t_index) == 0:
        return
    if (t_index - lookback + 1).min() < rng[0] or (t_index + horizon).max() >= rng[1]:
        raise AssertionError("Có cửa sổ vắt qua ranh giới tập")
