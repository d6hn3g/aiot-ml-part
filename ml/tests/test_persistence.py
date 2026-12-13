import numpy as np

from irrigation_ml import schema as S
from irrigation_ml.evaluation.compare import comparison_table
from irrigation_ml.evaluation.metrics import regression_metrics
from irrigation_ml.models.persistence import PersistenceModel
from irrigation_ml.scaling.scaler import MinMaxScaler


def test_constant_series_zero_error():
    feats = [S.SM, S.TEMP]
    sc = MinMaxScaler({S.SM: {"min": 0, "max": 100}, S.TEMP: {"min": 0, "max": 50}})
    X = np.full((50, 6, 2), 42.0)
    y = np.full(50, 42.0)
    m = PersistenceModel(feats, sc).fit(X, y)
    r = regression_metrics(y, m.predict(X), y)
    assert r["mae"] == 0 and r["rmse"] == 0
    assert r["mbe"] == 0
    assert r["p95_abs_error"] == 0
    assert r["max_abs_error"] == 0


def test_regression_metrics_report_bias_and_tail_errors():
    y = np.array([1.0, 2.0, 4.0, 8.0])
    yhat = np.array([2.0, 0.0, 4.0, 12.0])

    r = regression_metrics(y, yhat)

    assert r["mbe"] == r["bias"] == 0.75
    assert np.isclose(r["p95_abs_error"], 3.7)
    assert r["max_abs_error"] == 4.0


def test_comparison_table_includes_tail_metrics():
    metrics = regression_metrics(np.array([1.0, 2.0]), np.array([2.0, 4.0]), np.array([1.0, 1.0]))
    results = {
        "toy": {
            "val": {
                "overall": metrics,
                "slices": {"natural_drying": metrics, "irrigated": metrics},
                "bands": {"near_threshold": metrics},
            }
        }
    }

    table = comparison_table(results)

    assert table.loc["toy", "MBE"] == metrics["mbe"]
    assert table.loc["toy", "P95_abs_error"] == metrics["p95_abs_error"]
    assert table.loc["toy", "Max_abs_error"] == metrics["max_abs_error"]
