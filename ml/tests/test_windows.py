import numpy as np
import pandas as pd

from irrigation_ml import schema as S
from irrigation_ml.dataset import make_windows
from irrigation_ml.utils.config import resolve_features
from irrigation_ml.windowing.sliding_window import build_windows


def test_shape_and_label(prepared, cfg):
    L, H = cfg["windows"]["lookback"], cfg["windows"]["horizon"]
    feats = resolve_features(cfg, "lstm")
    assert len(feats) == 8 and "sm_rise_12" not in feats
    ws = make_windows(prepared.grids, prepared.ranges, feats, cfg)["train"]
    assert ws.X.shape[1:] == (L, len(feats))
    g = prepared.grids["zone_1"]
    m = ws.zone_id == "zone_1"
    t = ws.t_index[m]
    np.testing.assert_allclose(ws.y[m], g[S.SM].to_numpy()[t + H])
    np.testing.assert_allclose(ws.X[m][:, -1, 0], g[S.SM].to_numpy()[t], rtol=1e-5)


def test_no_window_crosses_segment_break(prepared, cfg):
    L, H = cfg["windows"]["lookback"], cfg["windows"]["horizon"]
    for z, g in prepared.grids.items():
        ws = build_windows(g, resolve_features(cfg, "lstm"), L, H)
        seg = g[S.SEGMENT_ID].to_numpy()
        for off in range(-L + 1, H + 1):
            assert (seg[ws.t_index + off] == ws.segment_id).all()
        assert (ws.segment_id >= 0).all()


def _toy_grid(n=40, gap_at=None, gap_len=0):
    from irrigation_ml.utils.config import load_config
    from irrigation_ml.preprocessing.pipeline import prepare_grid
    cfg = load_config()
    ts = pd.date_range("2026-01-01", periods=n, freq="5min", tz="UTC")
    tel = pd.DataFrame({S.TIMESTAMP: ts, S.SM: np.linspace(60, 50, n), S.TEMP: 28.0 + np.arange(n) * 0.01,
                        S.RH: 70.0 + np.arange(n) * 0.01, S.LUX: 100.0 + np.arange(n), S.SENSOR_FLAG: "VALID"})
    if gap_at is not None:
        tel = tel.drop(index=range(gap_at, gap_at + gap_len))
    return prepare_grid(tel, None, cfg), cfg


def test_long_gap_breaks_windows():
    g, cfg = _toy_grid(gap_at=20, gap_len=3)
    ws = build_windows(g, resolve_features(cfg, "lstm"), 6, 6)
    for t in ws.t_index:   # không cửa sổ nào chứa đoạn mất 20..22
        assert not (t - 5 <= 22 and t + 6 >= 20)


def test_short_gap_is_bridged():
    g, cfg = _toy_grid(gap_at=20, gap_len=2)
    ws = build_windows(g, resolve_features(cfg, "lstm"), 6, 6)
    assert any(t - 5 <= 20 <= t for t in ws.t_index)
