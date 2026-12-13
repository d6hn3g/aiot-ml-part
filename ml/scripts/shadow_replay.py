"""Chạy lại một đoạn dữ liệu qua Predictor + decide(run_mode="shadow") như server sẽ làm.

Mỗi mốc: dự báo (hoặc mã lỗi -> fallback) -> quyết định AI ở chế độ shadow (chỉ ghi, không
phát lệnh) song song với quyết định của luật ngưỡng. Ghi CSV để đối chiếu với notebook.

python scripts/shadow_replay.py --bundle artifacts/models/<ver> --telemetry ... --irrigations ... \
    --zone zone_2 --from 2026-03-10T00:00:00Z --to 2026-03-12T00:00:00Z
"""
import argparse

import numpy as np
import pandas as pd

import _common  # noqa: F401
from irrigation_ml import schema as S
from irrigation_ml.decision import HysteresisPolicy, HysteresisState, decide
from irrigation_ml.io.load_export_csv import load_export
from irrigation_ml.preprocessing.time_grid import cell_of
from irrigation_ml.serving import InputWindow, Predictor
from irrigation_ml.utils.paths import resolve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--telemetry", required=True); ap.add_argument("--irrigations")
    ap.add_argument("--zone", required=True)
    ap.add_argument("--from", dest="t0", required=True); ap.add_argument("--to", dest="t1", required=True)
    ap.add_argument("--out", default="reports/shadow_replay.csv")
    a = ap.parse_args()
    pred = Predictor.load(resolve(a.bundle))
    cfg = pred.cfg
    tel, irr = load_export(resolve(a.telemetry), resolve(a.irrigations) if a.irrigations else None)
    tel, irr = tel[tel[S.ZONE_ID] == a.zone], irr[irr[S.ZONE_ID] == a.zone]
    freq, tol = cfg["data"]["grid_freq_minutes"], cfg["data"]["grid_tolerance_seconds"]
    tcell, icell = cell_of(tel[S.TIMESTAMP], freq, tol), cell_of(irr[S.TIMESTAMP], freq, tol)
    policy = HysteresisPolicy.from_config(cfg["eval"])
    st_ai, st_rule = HysteresisState(), HysteresisState()
    hist = pd.Timedelta(minutes=freq * cfg["serving"]["history_steps"])
    rows = []
    for t in pd.date_range(pd.Timestamp(a.t0), pd.Timestamp(a.t1), freq=f"{freq}min"):
        h = tel[(tcell <= t) & (tcell > t - hist)]
        if h.empty or cell_of(h[S.TIMESTAMP], freq, tol).max() != t:
            continue
        r = pred.predict(InputWindow(a.zone, t + pd.Timedelta(seconds=60), h, irr[icell <= t]))
        last = h.sort_values(S.TIMESTAMP).iloc[-1]
        sm_ok = pd.notna(last[S.SM]) and last.get(S.SENSOR_FLAG, "VALID") == "VALID"
        sm = float(last[S.SM]) if sm_ok else np.nan
        ai = decide(policy, st_ai, "AI", sm, r.ok, r.predicted_sm_pct, "shadow", sm_ok)
        rule = decide(policy, st_rule, "THRESHOLD", sm, soil_sensor_valid=sm_ok)
        rows.append({"t": t, "sm_pct": sm, "predicted_sm_pct": r.predicted_sm_pct, "target_at": r.target_at,
                     "error_code": r.error_code, "latency_ms": r.latency_ms, "ai_would_irrigate": ai.would_irrigate,
                     "ai_issue_command": ai.issue_command, "ai_reason": ai.reason,
                     "rule_issue_command": rule.issue_command})
    df = pd.DataFrame(rows)
    out = resolve(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    ok = df["error_code"].isna()
    print(f"{len(df)} mốc, dự báo OK {ok.mean():.1%}, P95 latency {df['latency_ms'].quantile(.95):.1f} ms, "
          f"lỗi: {df.loc[~ok, 'error_code'].value_counts().to_dict()}")
    print(f"AI(shadow) muốn tưới {df['ai_would_irrigate'].sum()} mốc, phát lệnh {df['ai_issue_command'].sum()} "
          f"(phải = 0); luật ngưỡng phát {df['rule_issue_command'].sum()} -> {out}")


if __name__ == "__main__":
    main()
