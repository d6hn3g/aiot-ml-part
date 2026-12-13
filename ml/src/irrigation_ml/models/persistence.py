from __future__ import annotations

from pathlib import Path

import numpy as np

from .base import ForecastModel


class PersistenceModel(ForecastModel):
    name = "persistence"

    def fit(self, X, y, X_val=None, y_val=None):
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.sm_now(X)

    def _save(self, d: Path) -> None:
        pass

    @classmethod
    def _load(cls, d, features, scaler, params):
        return cls(features, scaler, params)
