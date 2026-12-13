"""Tên cột, đơn vị, enum cờ – nguồn chân lý của ml/ (PROJECT_STRUCTURE mục 7.2)."""
from __future__ import annotations

from enum import Enum

# ---- Cột đầu vào (telemetry đã xử lý từ server, hoặc nguồn đã ánh xạ) ----
TIMESTAMP = "timestamp"          # UTC, tz-aware (từ measured_at; NULL -> bỏ dòng)
ZONE_ID = "zone_id"
NODE_ID = "node_id"
SM = "sm_pct"                    # chỉ số ẩm đất tương đối, %
TEMP = "temp_c"                  # °C
RH = "rh_pct"                    # %RH
LUX = "lux"                      # lx (BH1750)
LIGHT_PCT = "light_pct"          # % (chỉ có ở dataset công khai, LDR) – KHÔNG phải lux
SENSOR_FLAG = "sensor_flag"
WATER_FLAG = "water_flag"
CALIBRATION_VERSION = "calibration_version"
RULE_VERSION = "rule_version"
RUN_PHASE = "run_phase"

# ---- Cột lần tưới ----
WATER_ML = "water_ml"            # mL, NULL khi cân lỗi
OUTCOME = "outcome"              # COMPLETED / ABORTED / ...

# ---- Cột lưới 5 phút (grid_5min.parquet) ----
IRRIGATION_ML = "irrigation_ml"          # tổng mL tưới trong ô (0 nếu không tưới)
IRRIGATION_KNOWN = "irrigation_known"    # 0 nếu có tưới mà không rõ lượng
IRRIGATION_EVENTS = "irrigation_events"  # số lần tưới trong ô
HOUR = "hour"
HOUR_SIN = "hour_sin"
HOUR_COS = "hour_cos"
DELTA_SM = "delta_sm"
MINUTES_SINCE_IRR = "minutes_since_irrigation"
QUALITY_FLAG = "quality_flag"            # GOOD / INVALID
SEGMENT_ID = "segment_id"                # -1 = không thuộc đoạn liên tục nào
IN_SOAK = "in_soak"
HAS_IRRIGATION = "has_irrigation"
OBSERVED_SUFFIX = "_observed"            # cột bool: giá trị gốc (không phải nội suy)

SENSOR_COLUMNS = [SM, TEMP, RH, LUX, LIGHT_PCT]
SM_LAGS = [f"sm_lag_{k}" for k in range(1, 6)]

GRID_COLUMNS = [
    TIMESTAMP, ZONE_ID, NODE_ID, SM, TEMP, RH, LUX, LIGHT_PCT, IRRIGATION_ML, IRRIGATION_KNOWN,
    HOUR, HOUR_SIN, HOUR_COS, DELTA_SM, MINUTES_SINCE_IRR, QUALITY_FLAG, SEGMENT_ID,
    HAS_IRRIGATION, IN_SOAK, CALIBRATION_VERSION, RULE_VERSION, RUN_PHASE,
]


class SensorFlag(str, Enum):
    """Cờ chi tiết phía server (measurements_processed.sensor_flag)."""
    VALID = "VALID"
    SENSOR_FAULT = "SENSOR_FAULT"
    STEP_ANOMALY = "STEP_ANOMALY"


class WaterFlag(str, Enum):
    OK = "OK"
    WATER_EMPTY = "WATER_EMPTY"
    SCALE_INVALID = "SCALE_INVALID"
    REFILL = "REFILL"


class QualityFlag(str, Enum):
    GOOD = "GOOD"
    INVALID = "INVALID"


def map_sensor_flag(flag: object) -> str:
    """VALID -> GOOD; còn lại (SENSOR_FAULT, STEP_ANOMALY, rỗng, lạ) -> INVALID.

    `water_flag` KHÔNG ảnh hưởng sm_pct (chỉ dùng để loại lượng nước).
    """
    if flag is None:
        return QualityFlag.INVALID.value
    return QualityFlag.GOOD.value if str(flag).upper() == SensorFlag.VALID.value else QualityFlag.INVALID.value


# Phase thí nghiệm bị loại khỏi dataset đánh giá chính
EXCLUDED_PHASES = {"calibration", "pilot", "fault_test"}
