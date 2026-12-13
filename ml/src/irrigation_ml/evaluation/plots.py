"""Hình: dự báo vs thực, sai số theo vùng ẩm, đường học. matplotlib là tùy chọn."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def forecast_vs_actual(ws, preds: dict[str, np.ndarray], path: str | Path, n: int = 600, policy=None) -> None:
    plt = _plt()
    order = np.argsort(ws.timestamp)[:n]
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(ws.timestamp[order], ws.y[order], color="black", lw=1.4, label="SM thực t+30'")
    for name, p in preds.items():
        ax.plot(ws.timestamp[order], p[order], lw=1, label=name)
    if policy is not None:
        ax.axhline(policy.theta_on, ls=":", color="tab:red", label=f"θ_on {policy.theta_on}")
        ax.axhline(policy.theta_off, ls=":", color="tab:blue", label=f"θ_off {policy.theta_off}")
    ax.set_ylabel("SM (%)"); ax.legend(loc="upper right", fontsize=8); fig.tight_layout()
    fig.savefig(path, dpi=120); plt.close(fig)


def learning_curve(history: dict, path: str | Path) -> None:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(history.get("train_loss", []), label="train"); ax.plot(history.get("val_loss", []), label="val")
    ax.set_xlabel("epoch"); ax.set_ylabel("MSE (Δ chuẩn hóa)"); ax.legend(); fig.tight_layout()
    fig.savefig(path, dpi=120); plt.close(fig)


def error_by_band(results: dict[str, dict], split: str, path: str | Path) -> None:
    plt = _plt()
    bands = ["dry", "mid", "wet", "near_threshold"]
    fig, ax = plt.subplots(figsize=(7, 3.5))
    w = 0.8 / max(1, len(results))
    for i, (name, r) in enumerate(results.items()):
        vals = [r[split]["bands"][b].get("mae", np.nan) for b in bands]
        ax.bar(np.arange(len(bands)) + i * w, vals, w, label=name)
    ax.set_xticks(np.arange(len(bands)) + w * (len(results) - 1) / 2, bands)
    ax.set_ylabel("MAE (%)"); ax.legend(); fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)
