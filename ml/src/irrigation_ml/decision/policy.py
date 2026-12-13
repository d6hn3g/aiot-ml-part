from __future__ import annotations
from dataclasses import dataclass
from .hysteresis import HysteresisPolicy, HysteresisState


@dataclass
class DecisionRecord:
    mode: str                    # THRESHOLD | AI
    run_mode: str                # shadow | active
    sm_measured: float
    predicted_sm: float | None
    trigger_signal: float
    would_irrigate: bool         # trạng thái đợt tưới sau mốc này
    issue_command: bool          # có chuyển sang safety_gate để tạo lệnh hay không
    fallback_used: bool
    reason: str


def decide(policy: HysteresisPolicy, state: HysteresisState, mode: str, sm_measured: float,
           prediction_ok: bool = False, predicted_sm: float | None = None,
           run_mode: str = "active", soil_sensor_valid: bool = True) -> DecisionRecord:
    if not soil_sensor_valid:
        state.active = False
        return DecisionRecord(mode, run_mode, sm_measured, predicted_sm, sm_measured, False, False, False,
                              "SOIL_SENSOR_FAULT_LOCK")
    fallback = mode == "AI" and not prediction_ok
    signal = predicted_sm if (mode == "AI" and prediction_ok) else sm_measured
    need = policy.step(state, sm_measured, signal)
    issue = need and not (mode == "AI" and run_mode == "shadow")
    reason = "FALLBACK_THRESHOLD" if fallback else ("SHADOW_ONLY" if mode == "AI" and run_mode == "shadow" else "OK")
    return DecisionRecord(mode, run_mode, sm_measured, predicted_sm, float(signal), need, issue, fallback, reason)
