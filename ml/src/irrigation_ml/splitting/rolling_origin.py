"""Fold tiến theo thời gian (train mở rộng dần, val ngay sau, có khoảng đệm)."""
from __future__ import annotations


def rolling_origin(n: int, n_folds: int, min_train_frac: float, gap: int) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    start = int(n * min_train_frac)
    step = (n - start) // n_folds
    folds = []
    for k in range(n_folds):
        tr_end = start + k * step
        va = (tr_end + gap, min(n, tr_end + step))
        if va[0] < va[1]:
            folds.append(((0, tr_end), va))
    return folds
