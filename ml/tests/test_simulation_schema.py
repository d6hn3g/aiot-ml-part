from copy import deepcopy

from irrigation_ml import schema as S
from irrigation_ml.dataset import make_windows
from irrigation_ml.io.load_export_csv import load_irrigations, load_telemetry
from irrigation_ml.simulation.generate import IRRIGATION_COLUMNS, generate
from irrigation_ml.utils.config import resolve_features


def test_generated_data_has_export_fields(cfg, tmp_path):
    telemetry, irrigations = generate(cfg)

    assert {
        "measured_at", S.ZONE_ID, S.NODE_ID, S.SM, S.TEMP, S.RH, S.LUX,
        S.SENSOR_FLAG, S.WATER_FLAG, S.CALIBRATION_VERSION, S.RULE_VERSION, S.RUN_PHASE,
    }.issubset(telemetry.columns)
    assert {"zone_id", "finished_at", "water_ml", "outcome"}.issubset(irrigations.columns)

    path = tmp_path / "telemetry.csv"
    telemetry.to_csv(path, index=False)
    normalized = load_telemetry(path)
    assert S.TIMESTAMP in normalized.columns
    assert normalized[S.TIMESTAMP].notna().all()


def test_generated_data_builds_lstm_training_windows(prepared, cfg):
    features = resolve_features(cfg, "lstm")
    windows = make_windows(prepared.grids, prepared.ranges, features, cfg)

    assert features == [
        S.SM, S.TEMP, S.RH, S.LUX, S.IRRIGATION_ML, S.HOUR_SIN, S.HOUR_COS, S.DELTA_SM,
    ]
    assert len(windows["train"]) > 0
    assert windows["train"].X.shape[1:] == (cfg["windows"]["lookback"], len(features))
    assert windows["train"].y.ndim == 1


def test_generated_irrigations_keep_schema_when_no_events(cfg, tmp_path):
    config = deepcopy(cfg)
    config["simulation"]["days"] = 1
    config["simulation"]["soil"]["sm_init"] = 100.0
    config["simulation"]["soil"]["noise_sd"] = 0.0
    config["simulation"]["controller"]["random_irrigation_prob"] = 0.0

    _, irrigations = generate(config)

    assert irrigations.empty
    assert irrigations.columns.tolist() == IRRIGATION_COLUMNS

    path = tmp_path / "irrigations.csv"
    irrigations.to_csv(path, index=False)
    loaded = load_irrigations(path)
    assert loaded.empty
    assert {S.ZONE_ID, S.TIMESTAMP, S.WATER_ML, S.OUTCOME}.issubset(loaded.columns)
