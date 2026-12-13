from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor

from .. import schema as S
from .base import ForecastModel


class RandomForestModel(ForecastModel):
    """RF trên cửa sổ làm phẳng (6×F) hoặc bộ gọn (đặc trưng tại t + lag SM 1..5).

    Học Δ = SM_{t+6} − SM_t (theo %) rồi cộng lại SM_t: cây không ngoại suy được mức SM,
    còn Δ thì nằm trong dải đã thấy.
    """
    name = "rf"

    def _table(self, X: np.ndarray) -> np.ndarray:
        Xs = self.scaler.transform(X, self.features)
        if self.params.get("input", "flatten") == "compact":
            sm = Xs[:, :, self.sm_idx]
            lags = sm[:, -2::-1][:, :5]                  # SM_{t-1}..SM_{t-5}
            return np.concatenate([Xs[:, -1, :], lags], axis=1)
        return Xs.reshape(len(Xs), -1)

    def table_feature_names(self, lookback: int) -> list[str]:
        if self.params.get("input", "flatten") == "compact":
            return self.features + S.SM_LAGS
        return [f"{f}@t-{lookback - 1 - i}" for i in range(lookback) for f in self.features]

    def _make(self) -> RandomForestRegressor:
        p = self.params
        return RandomForestRegressor(
            n_estimators=int(p.get("n_estimators", 200)), min_samples_leaf=int(p.get("min_samples_leaf", 5)),
            max_depth=p.get("max_depth"), max_features=p.get("max_features", 0.5),
            n_jobs=int(p.get("n_jobs", -1)), random_state=int(p.get("seed", 42)))

    def fit(self, X, y, X_val=None, y_val=None):
        self.rf = self._make()
        self.rf.fit(self._table(X), y - self.sm_now(X))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        # dự báo 1 cửa sổ (serving): chạy 1 luồng, tránh chi phí khởi tạo song song (~100 ms)
        self.rf.n_jobs = 1 if len(X) < 1000 else int(self.params.get("n_jobs", -1))
        return self.sm_now(X) + self.rf.predict(self._table(X))

    def feature_importance(self, lookback: int) -> dict[str, float]:
        return dict(zip(self.table_feature_names(lookback), self.rf.feature_importances_.tolist()))

    def _save(self, d: Path) -> None:
        joblib.dump(self.rf, d / "rf.joblib", compress=3)

    @classmethod
    def _load(cls, d, features, scaler, params):
        m = cls(features, scaler, params)
        m.rf = joblib.load(d / "rf.joblib")
        return m
