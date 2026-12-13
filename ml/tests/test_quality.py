import numpy as np
import pandas as pd

from irrigation_ml import schema as S
from irrigation_ml.preprocessing.quality import flatline, step_anomaly


def test_flag_mapping():
    assert S.map_sensor_flag("VALID") == "GOOD"
    for f in ("SENSOR_FAULT", "STEP_ANOMALY", None, "???"):
        assert S.map_sensor_flag(f) == "INVALID"


def test_step_anomaly_flags_spike_only_once():
    sm = np.array([50, 50.2, 76, 50.1, 50.0])
    bad = step_anomaly(sm, np.zeros(5, bool), 20)
    assert bad.tolist() == [False, False, True, False, False]


def test_step_allowed_when_irrigated():
    sm = np.array([40, 65.0])
    assert not step_anomaly(sm, np.array([False, True]), 20).any()


def test_flatline_is_causal():
    s = pd.Series([1, 2, 3, 3, 3, 3, 4], dtype=float)
    assert flatline(s, 3, 1e-9).tolist() == [False, False, False, False, True, True, False]
