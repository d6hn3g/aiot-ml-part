"""Bộ điều khiển giả lập: LUẬT HAI NGƯỠNG CÓ TRỄ (dùng chung decision.hysteresis) + tưới ngẫu nhiên."""
from __future__ import annotations

import numpy as np

from ..decision.hysteresis import HysteresisPolicy, HysteresisState


class ControllerSim:
    def __init__(self, policy: HysteresisPolicy, ccfg: dict, soak_steps: int, rng: np.random.Generator):
        self.policy, self.c, self.soak_steps, self.rng = policy, ccfg, soak_steps, rng
        self.state = HysteresisState()
        self.cooldown = 0

    def decide(self, sm_measured: float | None) -> float:
        """Trả lượng nước (mL) phát ở mốc này, 0 nếu không tưới."""
        if self.cooldown > 0:
            self.cooldown -= 1
            return 0.0
        need = False
        if sm_measured is not None:          # SEN0193 lỗi -> khóa tưới tự động
            need = self.policy.step(self.state, sm_measured)
        if not need and self.rng.random() < self.c["random_irrigation_prob"]:
            need = True
        if not need:
            return 0.0
        self.cooldown = self.soak_steps
        return max(1.0, self.rng.normal(self.c["pulse_ml"], self.c["pulse_ml_sd"]))
