import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from irrigation_ml.dataset import prepare  # noqa: E402
from irrigation_ml.io.load_export_csv import load_irrigations, load_telemetry  # noqa: E402
from irrigation_ml.simulation.generate import generate  # noqa: E402
from irrigation_ml.utils.config import load_config  # noqa: E402


@pytest.fixture(scope="session")
def cfg():
    c = load_config(ROOT / "configs")
    c["simulation"]["days"] = 14
    return c


@pytest.fixture(scope="session")
def raw(cfg, tmp_path_factory):
    """Dữ liệu giả lập 14 ngày, đi qua đúng đường đọc CSV export như dữ liệu thật."""
    tel, irr = generate(cfg)
    d = tmp_path_factory.mktemp("sim")
    tel.to_csv(d / "telemetry.csv", index=False)
    irr.to_csv(d / "irrigations.csv", index=False)
    return load_telemetry(d / "telemetry.csv"), load_irrigations(d / "irrigations.csv")


@pytest.fixture(scope="session")
def prepared(cfg, raw):
    return prepare(raw[0], raw[1], cfg)
