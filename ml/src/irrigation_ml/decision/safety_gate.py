from __future__ import annotations
from dataclasses import dataclass, field


@dataclass
class GateInput:
    node_online: bool
    zone_mode: str                    # MANUAL | THRESHOLD | AI
    request_mode: str                 # chế độ của yêu cầu
    has_active_irrigate: bool         # đã có IRRIGATE PENDING/ACCEPTED cho vùng
    in_soak: bool
    pulse_sec: float
    max_duration_sec: float
    water_flag: str                   # OK | WATER_EMPTY | ...
    soil_sensor_flag: str             # VALID | SENSOR_FAULT | STEP_ANOMALY
    data_age_sec: float
    max_data_age_sec: float = 600.0
    hard_pulse_limit_sec: float = 30.0


@dataclass
class GateResult:
    allowed: bool
    violations: list[str] = field(default_factory=list)
    http_status: int = 200


CONFLICT = {"ACTIVE_COMMAND", "IN_SOAK"}


def check_safety(g: GateInput) -> GateResult:
    v: list[str] = []
    if not g.node_online:
        v.append("NODE_OFFLINE")
    if g.request_mode == "MANUAL":
        if g.zone_mode != "MANUAL":
            v.append("MODE_MISMATCH")
    elif g.request_mode != g.zone_mode:
        v.append("MODE_MISMATCH")
    if g.has_active_irrigate:
        v.append("ACTIVE_COMMAND")
    if g.in_soak:
        v.append("IN_SOAK")
    if not (1 <= g.pulse_sec <= g.max_duration_sec <= g.hard_pulse_limit_sec):
        v.append("PULSE_OUT_OF_RANGE")
    if g.water_flag == "WATER_EMPTY":
        v.append("WATER_EMPTY")
    if g.soil_sensor_flag != "VALID":
        v.append("SENSOR_FAULT")
    if g.data_age_sec > g.max_data_age_sec:
        v.append("STALE_DATA")
    if not v:
        return GateResult(True)
    status = 409 if set(v) <= CONFLICT else 400
    return GateResult(False, v, status)
