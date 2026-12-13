import numpy as np

from irrigation_ml.preprocessing.gaps import interpolate_limited
from irrigation_ml.utils.config import load_config


def test_config_single_value():
    assert load_config()["quality"]["max_gap_interp"] == 2


def test_interpolates_up_to_two():
    x = np.array([1, np.nan, np.nan, 4, np.nan, 6], float)
    y, obs = interpolate_limited(x, 2)
    np.testing.assert_allclose(y, [1, 2, 3, 4, 5, 6])
    assert obs.tolist() == [True, False, False, True, False, True]


def test_long_gap_and_edges_left_nan():
    x = np.array([np.nan, 1, np.nan, np.nan, np.nan, 5, np.nan], float)
    y, _ = interpolate_limited(x, 2)
    assert np.isnan(y[0]) and np.isnan(y[2:5]).all() and np.isnan(y[6])
