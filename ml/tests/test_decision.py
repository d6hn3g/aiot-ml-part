from irrigation_ml.decision import (GateInput, HysteresisPolicy, HysteresisState, check_safety, decide)


def test_hysteresis_two_thresholds():
    p, st = HysteresisPolicy(40.5, 50.0), HysteresisState()
    seq = [45, 41, 40.4, 43, 47, 49.9, 50.0, 45, 41]
    out = [p.step(st, s) for s in seq]
    assert out == [False, False, True, True, True, True, False, False, False]


def test_ai_uses_forecast_to_start_but_measured_to_stop():
    p, st = HysteresisPolicy(40.5, 50.0), HysteresisState()
    assert p.step(st, 43.0, trigger_signal=40.0)        # dự báo chạm ngưỡng -> bật sớm
    assert p.step(st, 49.0, trigger_signal=60.0)        # dừng chỉ khi SM ĐO >= theta_off
    assert not p.step(st, 50.2, trigger_signal=30.0)


def test_shadow_never_issues():
    p, st = HysteresisPolicy(), HysteresisState()
    r = decide(p, st, "AI", 45.0, prediction_ok=True, predicted_sm=39.0, run_mode="shadow")
    assert r.would_irrigate and not r.issue_command and r.reason == "SHADOW_ONLY"


def test_fallback_when_prediction_fails():
    p, st = HysteresisPolicy(), HysteresisState()
    r = decide(p, st, "AI", 40.0, prediction_ok=False, run_mode="active")
    assert r.fallback_used and r.would_irrigate and r.trigger_signal == 40.0


def test_soil_sensor_fault_locks():
    p, st = HysteresisPolicy(), HysteresisState(active=True)
    r = decide(p, st, "THRESHOLD", 30.0, soil_sensor_valid=False)
    assert not r.issue_command and not st.active


def _gate(**kw):
    base = dict(node_online=True, zone_mode="AI", request_mode="AI", has_active_irrigate=False, in_soak=False,
                pulse_sec=10, max_duration_sec=30, water_flag="OK", soil_sensor_flag="VALID", data_age_sec=60)
    base.update(kw)
    return check_safety(GateInput(**base))


def test_safety_gate():
    assert _gate().allowed
    assert _gate(has_active_irrigate=True).http_status == 409
    assert _gate(in_soak=True).http_status == 409
    assert _gate(pulse_sec=31, max_duration_sec=31).http_status == 400
    assert "WATER_EMPTY" in _gate(water_flag="WATER_EMPTY").violations
    assert "SENSOR_FAULT" in _gate(soil_sensor_flag="STEP_ANOMALY").violations
    assert "MODE_MISMATCH" in _gate(request_mode="MANUAL").violations
