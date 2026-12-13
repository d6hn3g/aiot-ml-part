"""Train < gap < Val < gap < Test; không cửa sổ nào vắt qua ranh giới; đặc trưng chỉ dùng quá khứ."""
import numpy as np
import pandas as pd
import pytest

from irrigation_ml import schema as S
from irrigation_ml.dataset import fit_subset, make_windows
from irrigation_ml.preprocessing.pipeline import prepare_grid
from irrigation_ml.splitting.time_split import time_split
from irrigation_ml.utils.config import resolve_features


def test_ranges_ordered_with_gap(prepared, cfg):
    gap = int(cfg["split"]["gap_steps"])
    assert gap == cfg["windows"]["lookback"] + cfg["windows"]["horizon"] - 1
    for r in prepared.ranges.values():
        assert r.train[1] + gap <= r.val[0]
        assert r.val[1] + gap <= r.test[0]


def test_overlapping_split_rejected():
    with pytest.raises(AssertionError):
        time_split(100, 0.7, 0.29, gap=11)


def test_windows_do_not_cross_split_boundaries(prepared, cfg):
    L, H = cfg["windows"]["lookback"], cfg["windows"]["horizon"]
    win = make_windows(prepared.grids, prepared.ranges, resolve_features(cfg, "lstm"), cfg)
    for z, r in prepared.ranges.items():
        spans = {}
        for split in ("train", "val", "test"):
            ws = win[split]
            t = ws.t_index[ws.zone_id == z]
            assert len(t) > 0
            lo, hi = getattr(r, split)
            assert (t - L + 1).min() >= lo and (t + H).max() < hi
            spans[split] = ((t - L + 1).min(), (t + H).max())
        assert spans["train"][1] < spans["val"][0] and spans["val"][1] < spans["test"][0]


def test_features_use_only_past(raw, cfg):
    """Thay đổi dữ liệu SAU t không được làm đổi đặc trưng tại các mốc <= t."""
    tel, irr = raw
    tel = tel[tel[S.ZONE_ID] == "zone_1"]
    irr = irr[irr[S.ZONE_ID] == "zone_1"]
    full = prepare_grid(tel, irr, cfg)
    cut = full[S.TIMESTAMP].iat[len(full) // 2]
    tel2 = tel.copy()
    after = tel2[S.TIMESTAMP] > cut + pd.Timedelta(minutes=1)
    rng = np.random.default_rng(0)
    for c in (S.SM, S.TEMP, S.RH, S.LUX):
        tel2.loc[after, c] = rng.uniform(10, 90, after.sum())
    irr2 = pd.concat([irr, pd.DataFrame({S.ZONE_ID: ["zone_1"], S.TIMESTAMP: [cut + pd.Timedelta(minutes=7)],
                                        S.WATER_ML: [500.0], S.OUTCOME: ["COMPLETED"]})])
    alt = prepare_grid(tel2, irr2, cfg)
    feats = list(dict.fromkeys(resolve_features(cfg, "lstm") + resolve_features(cfg, "rf")))
    # mốc <= cut - 1 bước (mốc cut có thể dùng điểm cut+5' để nội suy -> không phải "observed")
    m = full[S.TIMESTAMP] < cut
    a, b = full.loc[m, feats].to_numpy(), alt.loc[m, feats].to_numpy()
    np.testing.assert_allclose(a, b, equal_nan=True)


def test_interpolated_anchor_never_used(prepared, cfg):
    """Mốc t được nội suy (sẽ cần điểm t+1) không bao giờ là neo cửa sổ."""
    win = make_windows(prepared.grids, prepared.ranges, resolve_features(cfg, "lstm"), cfg)
    for split, ws in win.items():
        for z, g in prepared.grids.items():
            t = ws.t_index[ws.zone_id == z]
            assert g[S.SM + S.OBSERVED_SUFFIX].to_numpy()[t].all()
            assert g[S.SM + S.OBSERVED_SUFFIX].to_numpy()[t + cfg["windows"]["horizon"]].all()


def test_fit_subset_drops_future_irrigation(prepared, cfg):
    win = make_windows(prepared.grids, prepared.ranges, resolve_features(cfg, "lstm"), cfg)
    sub = fit_subset(win["train"], cfg)
    assert not sub.masks["future_irrigation"].any()
    assert len(sub) < len(win["train"])
