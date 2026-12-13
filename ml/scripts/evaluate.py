"""So sánh mô hình. --split val: chạy bao nhiêu lần cũng được.
--split test: CHỈ MỘT LẦN cho mỗi run sau khi đóng băng (ghi metrics_test.json, lần sau từ chối).

python scripts/evaluate.py --dataset ../data/processed/ds-sim-v0.1 --runs artifacts/runs/rf-... artifacts/runs/lstm-... --split test
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import _common  # noqa: F401
from irrigation_ml.dataset import make_windows
from irrigation_ml.decision.hysteresis import HysteresisPolicy
from irrigation_ml.evaluation.compare import comparison_table
from irrigation_ml.evaluation.report import evaluate_windows
from irrigation_ml.serving.artifact import load_bundle
from irrigation_ml.utils.paths import resolve
from train import load_dataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--report-dir", default="reports")
    ap.add_argument("--force", action="store_true", help="CHỈ dùng khi sửa lỗi đường ống, ghi chú lý do")
    a = ap.parse_args()
    cfg, manifest, grids, ranges, _ = load_dataset(resolve(a.dataset))
    results, preds, ws_ref = {}, {}, None
    for r in a.runs:
        run = resolve(r)
        if a.split == "test" and (run / "metrics_test.json").exists() and not a.force:
            raise SystemExit(f"{run.name}: Test đã chạy một lần (metrics_test.json). Không đánh giá lại.")
        model, feats, _, meta = load_bundle(run)
        ws = make_windows(grids, ranges, feats["features"], cfg)[a.split]
        yhat = model.predict(ws.X)
        res = {a.split: evaluate_windows(ws, yhat, cfg)}
        results[meta["model_version"]] = res
        preds[meta["model"]] = yhat
        ws_ref = ws
        if a.split == "test":
            out = {**res["test"], "evaluated_at": datetime.now(timezone.utc).isoformat(),
                   "dataset_version": manifest["dataset_version"]}
            (run / "metrics_test.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
            meta["frozen_at"] = out["evaluated_at"]
            (run / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str))
    base = {a.split: evaluate_windows(ws_ref, ws_ref.sm_t, cfg)}
    results = {"persistence (SM_t)": base, **results}
    table = comparison_table(results, a.split)
    rdir = resolve(a.report_dir) / f"{manifest['dataset_version']}_{a.split}"
    rdir.mkdir(parents=True, exist_ok=True)
    table.to_csv(rdir / "comparison.csv")
    try:
        md = table.to_markdown(floatfmt=".4f")
    except ImportError:  # tabulate chưa cài
        md = table.to_string(float_format=lambda x: f"{x:.4f}")
    (rdir / "comparison.md").write_text(md)
    dec = {k: v[a.split]["decision_trigger"] for k, v in results.items()}
    onset = {k: v[a.split]["decision_onset"] for k, v in results.items()}
    (rdir / "decision.json").write_text(json.dumps({"trigger": dec, "onset": onset}, indent=2))
    (rdir / "full_results.json").write_text(json.dumps(results, indent=2, default=float))
    try:
        from irrigation_ml.evaluation import plots
        plots.forecast_vs_actual(ws_ref, preds, rdir / "forecast_vs_actual.png",
                                 policy=HysteresisPolicy.from_config(cfg["eval"]))
        plots.error_by_band(results, a.split, rdir / "mae_by_band.png")
    except ImportError:
        pass
    print(table.to_string(float_format=lambda x: f"{x:.4f}"))
    print(f"-> {rdir}")


if __name__ == "__main__":
    main()
