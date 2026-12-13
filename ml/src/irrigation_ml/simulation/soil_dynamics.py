"""SM_{t+1} = SM_t − k_t·Δt + g·u_t + ε, k_t = k0·(1 + α·ΔT/T̄ + β·Lux/Lmax), kẹp [0, 100]."""
from __future__ import annotations

import numpy as np


class SoilModel:
    def __init__(self, scfg: dict, t_mean: float, lux_max: float, dt_hours: float, rng: np.random.Generator):
        self.c, self.t_mean, self.lux_max, self.dt, self.rng = scfg, t_mean, lux_max, dt_hours, rng
        self.sm = float(scfg["sm_init"])
        self.pending = np.zeros(int(scfg["infiltration_steps"]) + 1)   # nước đang thấm dần

    def add_water(self, ml: float) -> None:
        k = len(self.pending) - 1
        self.pending[1:] += ml / k      # thấm đều trong k mốc tiếp theo (độ trễ thấm)

    def step(self, temp: float, lux: float) -> float:
        c = self.c
        k = c["k0_per_hour"] * (1 + c["alpha"] * (temp - self.t_mean) / self.t_mean + c["beta"] * lux / self.lux_max)
        dry = max(k, 0.0) * self.dt * (self.sm / 50.0)   # đất càng khô càng bay hơi chậm
        water = self.pending[0]
        self.pending = np.r_[self.pending[1:], 0.0]
        self.sm = float(np.clip(self.sm - dry + c["gain_per_ml"] * water, 0, 100))
        return self.sm

    def measure(self) -> float:
        return float(np.clip(self.sm + self.rng.normal(0, self.c["noise_sd"]), 0, 100))
