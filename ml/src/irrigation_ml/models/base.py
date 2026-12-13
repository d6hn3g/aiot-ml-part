"""Giao diện chung: fit / predict / save / load.

predict nhận X CHƯA chuẩn hóa (N, L, F) và trả SM dự báo tại t+H theo %.
Chuẩn hóa nằm bên trong mô hình (dùng scaler fit trên Train) nên Predictor và
lúc huấn luyện đi qua đúng một đường mã.
"""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from .. import schema as S
from ..scaling.scaler import MinMaxScaler


class ForecastModel(ABC):
    name: str = "base"

    def __init__(self, features: list[str], scaler: MinMaxScaler, params: dict | None = None):
        self.features = list(features)
        self.scaler = scaler
        self.params = dict(params or {})
        if S.SM not in self.features:
            raise ValueError("Danh sách đặc trưng phải có sm_pct")
        self.sm_idx = self.features.index(S.SM)
        self.history: dict = {}

    def sm_now(self, X: np.ndarray) -> np.ndarray:
        return X[:, -1, self.sm_idx].astype(np.float64)

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray, X_val: np.ndarray | None = None,
            y_val: np.ndarray | None = None) -> "ForecastModel": ...

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray: ...

    @abstractmethod
    def _save(self, d: Path) -> None: ...

    @classmethod
    @abstractmethod
    def _load(cls, d: Path, features: list[str], scaler: MinMaxScaler, params: dict) -> "ForecastModel": ...

    def save(self, d: str | Path) -> None:
        d = Path(d)
        d.mkdir(parents=True, exist_ok=True)
        (d / "model_info.json").write_text(json.dumps({"name": self.name, "params": self.params}, indent=2))
        self._save(d)


def load_model(d: str | Path, features: list[str], scaler: MinMaxScaler) -> ForecastModel:
    from .registry import MODELS

    d = Path(d)
    info = json.loads((d / "model_info.json").read_text())
    return MODELS[info["name"]]._load(d, features, scaler, info["params"])
