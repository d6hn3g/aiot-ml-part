"""Predictor (đường suy luận, chỉ nhận lịch sử thô tới t) cho kết quả khớp lúc huấn luyện."""
import numpy as np
import pandas as pd
import pytest

from irrigation_ml import schema as S
from irrigation_ml.dataset import fit_subset, make_windows
from irrigation_ml.models.random_forest import RandomForestModel
from irrigation_ml.models.lstm import LSTMModel
from irrigation_ml.preprocessing.time_grid import cell_of
from irrigation_ml.serving import InputWindow, Predictor
from irrigation_ml.serving.artifact import save_bundle
from irrigation_ml.utils.config import resolve_features


@pytest.fixture(scope="module", params=["rf", "lstm"])
def bundle(request, prepared, cfg, raw, tmp_path_factory):
    feats = resolve_features(cfg, request.param)
    win = make_windows(prepared.grids, prepared.ranges, feats, cfg)
    tr = fit_subset(win["train"], cfg)
    if request.param == "rf":
        model = RandomForestModel(feats, prepared.scaler, {"n_estimators": 20, "min_samples_leaf": 5, "seed": 0})
    else:
        model = LSTMModel(feats, prepared.scaler, {"hidden_size": 16, "num_layers": 1, "max_epochs": 2, "seed": 0})
    model.fit(tr.X, tr.y, tr.X[:500], tr.y[:500])
    cal = sorted(raw[0][S.CALIBRATION_VERSION].unique().tolist())
    d = tmp_path_factory.mktemp(f"bundle_{request.param}")
    by_zone = {z: sorted(g[S.CALIBRATION_VERSION].unique().tolist()) for z, g in raw[0].groupby(S.ZONE_ID)}
    save_bundle(d, model, cfg, {"model_version": f"test-{request.param}", "calibration_versions": cal,
                                "calibration_by_zone": by_zone},
                cfg["windows"]["lookback"], cfg["windows"]["horizon"])
    return d, model, win["test"]


def _history(raw, cfg, zone, t_end, steps):
    tel, irr = raw
    tol = cfg["data"]["grid_tolerance_seconds"]
    freq = cfg["data"]["grid_freq_minutes"]
    tel = tel[tel[S.ZONE_ID] == zone]
    c = cell_of(tel[S.TIMESTAMP], freq, tol)
    tel = tel[(c <= t_end) & (c > t_end - pd.Timedelta(minutes=freq * steps))]
    irr = irr[irr[S.ZONE_ID] == zone]
    irr = irr[cell_of(irr[S.TIMESTAMP], freq, tol) <= t_end]
    return tel, irr


def test_predictor_matches_training_path(bundle, raw, cfg):
    d, model, test = bundle
    pred = Predictor.load(d)
    rng = np.random.default_rng(1)
    idx = rng.choice(len(test), size=40, replace=False)
    batch = model.predict(test.X[idx])
    steps = cfg["serving"]["history_steps"]
    n_ok = 0
    for k, i in enumerate(idx):
        t_end = pd.Timestamp(test.timestamp[i])
        tel, irr = _history(raw, cfg, test.zone_id[i], t_end, steps)
        res = pred.predict(InputWindow(test.zone_id[i], t_end + pd.Timedelta(minutes=1), tel, irr))
        if test.masks["soak"][i] and not res.ok:
            assert res.error_code in ("IN_SOAK",)
            continue
        assert res.ok, res
        assert res.predicted_sm_pct == pytest.approx(batch[k], abs=1e-4)
        assert pd.Timestamp(res.target_at) == t_end + pd.Timedelta(minutes=30)
        n_ok += 1
    assert n_ok >= 20


def test_rejections(bundle, raw, cfg):
    d, _, test = bundle
    pred = Predictor.load(d)
    i = int(np.flatnonzero(~test.masks["soak"])[0])
    t_end = pd.Timestamp(test.timestamp[i])
    zone = test.zone_id[i]
    tel, irr = _history(raw, cfg, zone, t_end, 300)
    now = t_end + pd.Timedelta(minutes=1)

    stale = pred.predict(InputWindow(zone, t_end + pd.Timedelta(minutes=40), tel, irr))
    assert not stale.ok and stale.error_code == "STALE_DATA"

    bad_cal = tel.copy(); bad_cal[S.CALIBRATION_VERSION] = "other-probe"
    assert pred.predict(InputWindow(zone, now, bad_cal, irr)).error_code == "CALIBRATION_MISMATCH"

    other_zone = tel.copy(); other_zone[S.CALIBRATION_VERSION] = "sim-cal-zone_1" if zone == "zone_2" else "sim-cal-zone_2"
    assert pred.predict(InputWindow(zone, now, other_zone, irr)).error_code == "CALIBRATION_MISMATCH"

    missing_col = tel.drop(columns=[S.RH])
    assert pred.predict(InputWindow(zone, now, missing_col, irr)).error_code == "MISSING_COLUMNS"

    gap = tel[(tel[S.TIMESTAMP] < t_end - pd.Timedelta(minutes=19)) | (tel[S.TIMESTAMP] > t_end - pd.Timedelta(minutes=4))]
    assert pred.predict(InputWindow(zone, now, gap, irr)).error_code == "GAP_TOO_LONG"

    last_bad = tel.copy()
    last_bad.loc[last_bad[S.TIMESTAMP].idxmax(), S.SENSOR_FLAG] = "SENSOR_FAULT"
    assert pred.predict(InputWindow(zone, now, last_bad, irr)).error_code == "LAST_SAMPLE_INVALID"

    soak = pd.concat([irr, pd.DataFrame({S.ZONE_ID: [zone], S.TIMESTAMP: [t_end - pd.Timedelta(minutes=8)],
                                         S.WATER_ML: [17.0], S.OUTCOME: ["COMPLETED"]})])
    assert pred.predict(InputWindow(zone, now, tel, soak)).error_code == "IN_SOAK"


def test_latency_budget(bundle, raw, cfg):
    d, _, test = bundle
    pred = Predictor.load(d)
    t_end = pd.Timestamp(test.timestamp[0])
    tel, irr = _history(raw, cfg, test.zone_id[0], t_end, cfg["serving"]["history_steps"])
    lat = [pred.predict(InputWindow(test.zone_id[0], t_end + pd.Timedelta(minutes=1), tel, irr)).latency_ms
           for _ in range(20)]
    assert np.percentile(lat, 95) <= cfg["serving"]["latency_budget_ms"]
