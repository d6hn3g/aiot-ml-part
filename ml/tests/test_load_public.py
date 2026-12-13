"""Kiểm thử bộ ánh xạ dataset công khai trên CSV giả cùng định dạng (1 phút, LDR %, nhãn bơm)."""
import numpy as np
import pandas as pd

from irrigation_ml import schema as S
from irrigation_ml.dataset import prepare
from irrigation_ml.io.load_public import load_public
from irrigation_ml.utils.config import load_config
from irrigation_ml.utils.paths import ML_ROOT


def _fake_csv(path, minutes=6 * 24 * 60):
    rng = np.random.default_rng(0)
    ts = 1_700_000_000 + 60 * np.arange(minutes)
    sm1 = 50 - (np.arange(minutes) % 900) * 0.012 + rng.normal(0, 0.3, minutes)
    pump1 = ((np.arange(minutes) % 900) > 880).astype(float)
    df = pd.DataFrame({"Timestamp": ts, "Soil Moisture 1": sm1, "Soil Moisture 2": sm1 + 2,
                       "Env Temp": 29 + rng.normal(0, 0.5, minutes), "Humidity": 78 + rng.normal(0, 1, minutes),
                       "LDR": np.clip(50 + 40 * np.sin(np.arange(minutes) / 229), 0, 100),
                       "Keladi": pump1, "Jasmine": pump1})
    df.loc[100, "Env Temp"] = -127          # mã lỗi cảm biến nhiệt
    df.loc[200, "Soil Moisture 1"] = 100     # kẹt biên
    df.loc[300:302, "Keladi"] = np.nan       # thiếu nhãn bơm
    df.to_csv(path, index=False)


def test_public_mapping(tmp_path):
    p = tmp_path / "public.csv"
    _fake_csv(p)
    cfg = load_config(overrides=[ML_ROOT / "configs" / "public_mendeley.yaml"])
    cfg["data"]["public"]["path"] = str(p)
    tel, ev = load_public(cfg)
    assert set(tel[S.ZONE_ID]) == {"zone_1", "zone_2"}
    assert S.LIGHT_PCT in tel.columns and S.LUX not in tel.columns
    assert tel[S.TEMP].min() >= 10 and tel[S.SM].max() <= 98
    assert (ev[S.WATER_ML].dropna() > 0).all()
    data = prepare(tel, ev, cfg)
    g = data.grids["zone_1"]
    assert (g[S.TIMESTAMP].diff().dropna() == pd.Timedelta(minutes=5)).all()
    assert g[S.HAS_IRRIGATION].sum() > 0
