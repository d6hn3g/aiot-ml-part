"""Đánh giá quyết định offline (vòng hở) – baseline là LUẬT HAI NGƯỠNG CÓ TRỄ.

1) Kích hoạt tại mốc t: "trong 30 phút tới SM có chạm theta_on không?"
   - nhãn:         min SM đo được trong (t, t+H] <= theta_on (mốc chạm ngưỡng luôn được đo
                   TRƯỚC khi luật ngưỡng kịp tưới, nên nhãn dùng được cả với dữ liệu vòng kín)
   - luật ngưỡng:  HysteresisPolicy.should_start(SM_t)        (phản ứng)
   - mô hình:      HysteresisPolicy.should_start(ŷ_{t+6})     (dự báo)
   Chỉ xét cửa sổ đầu vào sạch (không tưới, không nghỉ thấm trong [t−5, t]).
2) Thời điểm bật đợt tưới: chạy cùng HysteresisPolicy.step trên từng đoạn liên tục cho
   tín hiệu SM_t và tín hiệu ŷ; đo mô hình bật sớm hơn bao nhiêu phút và số đợt.
Đánh giá vòng hở không đo được tiết kiệm nước: việc đó thuộc thực nghiệm đối chứng (D5).
"""
import numpy as np

from __future__ import annotations
from ..decision.hysteresis import HysteresisPolicy, HysteresisState


def _prf(truth: np.ndarray, pred: np.ndarray) -> dict:
    tp = int(np.sum(truth & pred)); fp = int(np.sum(~truth & pred)); fn = int(np.sum(truth & ~pred))
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * p * r / (p + r) if (tp + fp) and (tp + fn) and (p + r) > 0 else float("nan")
    return {"precision": p, "recall": r, "f1": f1, "tp": tp, "fp": fp, "fn": fn, "positives": int(truth.sum())}


def trigger_metrics(y_min, yhat, sm_t, policy: HysteresisPolicy, mask: np.ndarray | None = None) -> dict:
    m = np.ones(len(y_min), bool) if mask is None else mask
    start = np.vectorize(policy.should_start, otypes=[bool])
    if not m.any():
        return {}
    truth = start(y_min[m]).astype(bool)
    return {"rule_threshold_SM_t": _prf(truth, start(sm_t[m]).astype(bool)),
            "model_forecast": _prf(truth, start(yhat[m]).astype(bool))}


def _episode_starts(sm, signal, policy: HysteresisPolicy) -> np.ndarray:
    st = HysteresisState()
    active = np.array([policy.step(st, s, g) for s, g in zip(sm, signal)])
    return np.flatnonzero(active & ~np.r_[False, active[:-1]])


def onset_lead_time(sm_t, yhat, segment_id, zone_id, t_index, policy: HysteresisPolicy, step_minutes: int) -> dict:
    """Ghép từng đợt bật theo mô hình với đợt bật gần nhất theo luật (sau nó, trong 2 giờ)."""
    leads, n_rule, n_model = [], 0, 0
    keys = np.char.add(np.asarray(zone_id).astype(str), np.asarray(segment_id).astype(str))
    for k in np.unique(keys):
        idx = np.flatnonzero(keys == k)
        idx = idx[np.argsort(t_index[idx])]
        if len(idx) < 2:
            continue
        # chỉ xét chuỗi neo liên tiếp
        breaks = np.flatnonzero(np.diff(t_index[idx]) != 1) + 1
        for run in np.split(idx, breaks):
            r = _episode_starts(sm_t[run], sm_t[run], policy)
            mo = _episode_starts(sm_t[run], yhat[run], policy)
            n_rule += len(r); n_model += len(mo)
            for s in mo:
                later = r[(r >= s) & (r - s <= 120 // step_minutes)]
                if len(later):
                    leads.append((later[0] - s) * step_minutes)
    leads = np.array(leads, float)
    return {"episodes_rule": n_rule, "episodes_model": n_model, "matched": int(len(leads)),
            "lead_minutes_mean": float(leads.mean()) if len(leads) else float("nan"),
            "lead_minutes_median": float(np.median(leads)) if len(leads) else float("nan")}
