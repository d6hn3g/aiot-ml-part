"""Sinh dữ liệu giả lập theo đúng định dạng CSV xuất từ server (telemetry + irrigations)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..decision.hysteresis import HysteresisPolicy
from .controller_sim import ControllerSim
from .faults import inject_faults
from .soil_dynamics import SoilModel
from .weather import simulate_weather

IRRIGATION_COLUMNS = [
    "zone_id", "cmd_id", "finished_at", "actual_pulse_sec", "water_ml", "outcome",
]


def generate(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    sc = cfg["simulation"]
    rng = np.random.default_rng(int(sc["seed"]))
    freq = int(cfg["data"]["grid_freq_minutes"])
    n = int(sc["days"]) * 24 * 60 // freq
    marks = pd.date_range(pd.Timestamp(sc["start"]), periods=n, freq=f"{freq}min", tz="UTC") \
        if pd.Timestamp(sc["start"]).tz is None else pd.date_range(pd.Timestamp(sc["start"]), periods=n, freq=f"{freq}min")
    policy = HysteresisPolicy.from_config(cfg["eval"])
    soak_steps = int(np.ceil(cfg["windows"]["soak_minutes"] / freq))
    tel_all, irr_all = [], []
    for zi, zone in enumerate(sc["zones"]):
        zrng = np.random.default_rng(int(sc["seed"]) + 101 * (zi + 1))
        w = simulate_weather(marks, sc["weather"], cfg["data"]["local_tz"], zrng)
        soil = SoilModel(sc["soil"], sc["weather"]["t_mean"], sc["weather"]["lux_max"], freq / 60.0, zrng)
        ctl = ControllerSim(policy, sc["controller"], soak_steps, zrng)
        rows, irr = [], []
        for i, t in enumerate(marks):
            soil.step(w["temp_c"].iat[i], w["lux"].iat[i])
            sm_meas = soil.measure()
            jitter = pd.Timedelta(seconds=float(zrng.uniform(0, 8)))
            rows.append({"node_id": f"node_{zi + 1}", "zone_id": zone, "seq": i + 1,
                         "measured_at": t + jitter, "sm_pct": round(sm_meas, 2),
                         "temp_c": round(w["temp_c"].iat[i], 2), "rh_pct": round(w["rh_pct"].iat[i], 2),
                         "lux": round(w["lux"].iat[i], 1), "sensor_flag": "VALID", "water_flag": "OK",
                         "calibration_version": f"sim-cal-{zone}", "rule_version": cfg["data"]["rule_version"],
                         "run_phase": "experiment"})
            ml = ctl.decide(sm_meas)
            if ml > 0:
                soil.add_water(ml)
                unknown = zrng.random() < sc["controller"]["water_unknown_prob"]
                irr.append({"zone_id": zone, "cmd_id": f"sim_{zone}_{i}",
                            "finished_at": t + jitter + pd.Timedelta(seconds=35),
                            "actual_pulse_sec": round(ml / (100 / 60), 1),
                            "water_ml": np.nan if unknown else round(ml, 1), "outcome": "COMPLETED"})
        tel = inject_faults(pd.DataFrame(rows), sc["faults"], zrng)
        tel_all.append(tel)
        irr_all.append(pd.DataFrame(irr, columns=IRRIGATION_COLUMNS))
    tel = pd.concat(tel_all, ignore_index=True)
    irr = pd.concat(irr_all, ignore_index=True)
    for df, col in ((tel, "measured_at"), (irr, "finished_at")):
        df[col] = pd.to_datetime(df[col], utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    return tel, irr
