"""LSTM nông: 1–2 lớp, 16–32 đơn vị, MSE, Adam, early stopping theo validation."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .. import schema as S
from .base import ForecastModel


class _Net(nn.Module):
    def __init__(self, n_features: int, hidden: int, layers: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(self.drop(out[:, -1, :])).squeeze(-1)


class LSTMModel(ForecastModel):
    """Đầu ra = Δ chuẩn hóa (Δ% / dải SM của Train). Chỉ số luôn tính sau khi đổi ngược về %."""
    name = "lstm"

    def _net(self) -> _Net:
        p = self.params
        return _Net(len(self.features), int(p.get("hidden_size", 32)), int(p.get("num_layers", 1)),
                    float(p.get("dropout", 0.0)))

    def n_params(self) -> int:
        return sum(p.numel() for p in self.net.parameters())

    def _target(self, X, y):
        return ((y - self.sm_now(X)) / self.scaler.range_of(S.SM)).astype(np.float32)

    def fit(self, X, y, X_val=None, y_val=None):
        p = self.params
        seed = int(p.get("seed", 0))
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        torch.set_num_threads(max(1, torch.get_num_threads()))
        self.net = self._net()
        opt = torch.optim.Adam(self.net.parameters(), lr=float(p.get("lr", 1e-3)))
        loss_fn = nn.MSELoss()
        Xt = torch.from_numpy(self.scaler.transform(X, self.features))
        yt = torch.from_numpy(self._target(X, y))
        has_val = X_val is not None and len(X_val) > 0
        if has_val:
            Xv = torch.from_numpy(self.scaler.transform(X_val, self.features))
            yv = torch.from_numpy(self._target(X_val, y_val))
        bs, best, best_state, wait = int(p.get("batch_size", 256)), np.inf, None, 0
        self.history = {"train_loss": [], "val_loss": []}
        for epoch in range(int(p.get("max_epochs", 100))):
            self.net.train()
            perm = rng.permutation(len(Xt))
            tot = 0.0
            for i in range(0, len(perm), bs):
                b = torch.from_numpy(perm[i:i + bs])
                opt.zero_grad()
                loss = loss_fn(self.net(Xt[b]), yt[b])
                loss.backward()
                opt.step()
                tot += loss.item() * len(b)
            self.history["train_loss"].append(tot / len(perm))
            if not has_val:
                continue
            self.net.eval()
            with torch.no_grad():
                vl = loss_fn(self.net(Xv), yv).item()
            self.history["val_loss"].append(vl)
            if vl < best - 1e-9:
                best, best_state, wait = vl, copy.deepcopy(self.net.state_dict()), 0
            else:
                wait += 1
                if wait >= int(p.get("patience", 10)):
                    break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.history["best_epoch"] = int(np.argmin(self.history["val_loss"])) + 1 if has_val else len(self.history["train_loss"])
        self.net.eval()
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        self.net.eval()
        with torch.no_grad():
            d = self.net(torch.from_numpy(self.scaler.transform(X, self.features))).numpy().astype(np.float64)
        return self.sm_now(X) + d * self.scaler.range_of(S.SM)

    def _save(self, d: Path) -> None:
        torch.save(self.net.state_dict(), d / "model.pt")

    @classmethod
    def _load(cls, d, features, scaler, params):
        m = cls(features, scaler, params)
        m.net = m._net()
        m.net.load_state_dict(torch.load(d / "model.pt", map_location="cpu", weights_only=True))
        m.net.eval()
        return m
