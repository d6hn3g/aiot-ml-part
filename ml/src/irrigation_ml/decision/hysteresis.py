from __future__ import annotations
from dataclasses import dataclass


@dataclass
class HysteresisState:
    active: bool = False


@dataclass(frozen=True)
class HysteresisPolicy:
    theta_on: float = 40.5
    theta_off: float = 50.0

    def __post_init__(self):
        if not self.theta_on < self.theta_off:
            raise ValueError("theta_on phải nhỏ hơn theta_off")

    def should_start(self, trigger_signal: float) -> bool:
        return trigger_signal <= self.theta_on

    def should_stop(self, sm_measured: float) -> bool:
        return sm_measured >= self.theta_off

    def step(self, state: HysteresisState, sm_measured: float, trigger_signal: float | None = None) -> bool:
        """Cập nhật trạng thái; trả True nếu ở mốc này CẦN một xung tưới (trước safety_gate)."""
        signal = sm_measured if trigger_signal is None else trigger_signal
        if state.active:
            if self.should_stop(sm_measured):
                state.active = False
        elif self.should_start(signal):
            state.active = True
        return state.active

    @classmethod
    def from_config(cls, eval_cfg: dict) -> "HysteresisPolicy":
        return cls(float(eval_cfg["theta_on"]), float(eval_cfg["theta_off"]))
