import numpy as np

from irrigation_ml import schema as S
from irrigation_ml.dataset import all_feature_columns, fit_scaler


def test_changing_val_test_does_not_change_scaler(prepared, cfg):
    cols = all_feature_columns(cfg)
    base = fit_scaler(prepared.grids, prepared.ranges, cols).params
    grids2 = {}
    for z, g in prepared.grids.items():
        g2 = g.copy()
        lo = prepared.ranges[z].train[1]
        for c in cols:
            g2.loc[g2.index >= lo, c] = g2.loc[g2.index >= lo, c] * 10 + 999
        grids2[z] = g2
    assert fit_scaler(grids2, prepared.ranges, cols).params == base


def test_no_clip_outside_unit_range(prepared, cfg):
    sc = prepared.scaler
    hi = sc.params[S.SM]["max"]
    X = np.array([[[hi + 10.0]]])
    assert sc.transform(X, [S.SM])[0, 0, 0] > 1.0
    np.testing.assert_allclose(sc.inverse(sc.transform(X, [S.SM]), [S.SM]), X, rtol=1e-5)
