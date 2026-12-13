import pandas as pd

from __future__ import annotations


def comparison_table(results: dict[str, dict], split: str = "val") -> pd.DataFrame:
    """Bảng so sánh mô hình: tổng + natural_drying + gần ngưỡng."""
    rows = []
    for name, r in results.items():
        s = r[split]
        rows.append({
            "model": name,
            "MAE": s["overall"]["mae"], "RMSE": s["overall"]["rmse"], "R2": s["overall"]["r2"],
            "MBE": s["overall"]["mbe"],
            "P95_abs_error": s["overall"]["p95_abs_error"],
            "Max_abs_error": s["overall"]["max_abs_error"],
            "skill_MAE": s["overall"].get("skill_mae"),
            "MAE_natural_drying": s["slices"]["natural_drying"].get("mae"),
            "P95_natural_drying": s["slices"]["natural_drying"].get("p95_abs_error"),
            "MAE_irrigated": s["slices"]["irrigated"].get("mae"),
            "P95_irrigated": s["slices"]["irrigated"].get("p95_abs_error"),
            "MAE_near_threshold": s["bands"]["near_threshold"].get("mae"),
            "n": s["overall"]["n"],
        })
    return pd.DataFrame(rows).set_index("model")
