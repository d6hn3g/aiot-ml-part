"""Min-Max fit CHỈ trên Train; lưu/đọc JSON. Không clip ngoài [0,1] khi đánh giá."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class MinMaxScaler:
    def __init__(self, params: dict[str, dict[str, float]] | None = None):
        self.params = params or {}

    def fit(self, frame, columns: list[str]) -> "MinMaxScaler":
        self.params = {}
        for c in columns:
            v = np.asarray(frame[c], dtype=float)
            v = v[~np.isnan(v)]
            if len(v) == 0:
                raise ValueError(f"Không có dữ liệu Train cho cột {c}")
            self.params[c] = {"min": float(v.min()), "max": float(v.max())}
        return self

    def _arrays(self, features: list[str]) -> tuple[np.ndarray, np.ndarray]:
        lo = np.array([self.params[f]["min"] for f in features], dtype=np.float64)
        hi = np.array([self.params[f]["max"] for f in features], dtype=np.float64)
        rng = np.where(hi - lo > 0, hi - lo, 1.0)
        return lo, rng

    def transform(self, X: np.ndarray, features: list[str]) -> np.ndarray:
        """X có trục cuối = đặc trưng theo đúng thứ tự `features`. Không clip."""
        lo, rng = self._arrays(features)
        return ((X - lo) / rng).astype(np.float32)

    def inverse(self, Xs: np.ndarray, features: list[str]) -> np.ndarray:
        lo, rng = self._arrays(features)
        return Xs * rng + lo

    def range_of(self, feature: str) -> float:
        p = self.params[feature]
        r = p["max"] - p["min"]
        return r if r > 0 else 1.0

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"type": "minmax", "params": self.params}, indent=2), encoding="utf-8")

    @classmethod
    def from_json(cls, path: str | Path) -> "MinMaxScaler":
        return cls(json.loads(Path(path).read_text(encoding="utf-8"))["params"])
