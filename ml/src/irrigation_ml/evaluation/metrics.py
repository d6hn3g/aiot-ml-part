"""Regression metrics in soil-moisture percentage points, after inverse scaling."""
import numpy as np

from __future__ import annotations


def regression_metrics(y: np.ndarray, yhat: np.ndarray, y_base: np.ndarray | None = None) -> dict:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    n = len(y)
    if n == 0:
        return {"n": 0}
    err = yhat - y
    abs_err = np.abs(err)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = float(1 - np.sum(err ** 2) / ss_tot) if ss_tot > 0 else float("nan")
    mbe = float(err.mean())
    out = {
        "n": n,
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "bias": mbe,
        "mbe": mbe,
        "p95_abs_error": float(np.quantile(abs_err, 0.95)),
        "max_abs_error": float(np.max(abs_err)),
    }
    if y_base is not None:
        mae_b = float(np.mean(np.abs(np.asarray(y_base, float) - y)))
        out["mae_baseline"] = mae_b
        out["skill_mae"] = float(1 - mae / mae_b) if mae_b > 0 else float("nan")
    return out
