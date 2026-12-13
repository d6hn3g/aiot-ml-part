"""raw -> lưới 5 phút -> dataset cửa sổ có phiên bản (+ manifest, báo cáo chất lượng).

python scripts/make_dataset.py --source export_csv --telemetry ../data/raw/sim/telemetry.csv \
    --irrigations ../data/raw/sim/irrigations.csv --version ds-sim-v0.1
python scripts/make_dataset.py --source public_mendeley --override configs/public_mendeley.yaml
"""
import argparse
import json
from datetime import datetime, timezone

import yaml

import _common  # noqa: F401
from irrigation_ml import schema as S
from irrigation_ml.dataset import all_feature_columns, count_dry_wet_cycles, make_windows, prepare
from irrigation_ml.io.write_dataset import write_grid, write_manifest, write_windows
from irrigation_ml.preprocessing.pipeline import base_columns
from irrigation_ml.quality_report import to_html, zone_quality
from irrigation_ml.utils.config import config_hash, load_config, resolve_features
from irrigation_ml.utils.paths import git_commit, resolve


def load_source(a, cfg):
    src = a.source or cfg["data"]["source"]
    if src == "export_csv":
        from irrigation_ml.io.load_export_csv import load_export
        return load_export(resolve(a.telemetry or cfg["data"]["paths"]["telemetry_csv"]),
                           resolve(a.irrigations or cfg["data"]["paths"]["irrigations_csv"]))
    if src == "public_mendeley":
        from irrigation_ml.io.load_public import load_public
        if a.public_path:
            cfg["data"]["public"]["path"] = a.public_path
        return load_public(cfg)
    if src == "postgres":
        from irrigation_ml.io.load_postgres import load_postgres
        return load_postgres(cfg)
    raise SystemExit(f"Nguồn không hỗ trợ: {src}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["export_csv", "public_mendeley", "postgres"])
    ap.add_argument("--telemetry"); ap.add_argument("--irrigations"); ap.add_argument("--public-path")
    ap.add_argument("--override", action="append", default=[])
    ap.add_argument("--config-dir"); ap.add_argument("--version")
    a = ap.parse_args()
    cfg = load_config(a.config_dir, [resolve(o) for o in a.override])
    if a.version:
        cfg["data"]["dataset_version"] = a.version
    if a.source:
        cfg["data"]["source"] = a.source
    tel, events = load_source(a, cfg)
    data = prepare(tel, events, cfg)
    feats = resolve_features(cfg, "lstm")
    windows = make_windows(data.grids, data.ranges, feats, cfg)

    out = resolve(cfg["data"]["paths"]["processed_dir"]) / cfg["data"]["dataset_version"]
    out.mkdir(parents=True, exist_ok=True)
    write_grid(data.grids, out / "grid_5min.parquet")
    for split, ws in windows.items():
        write_windows(ws, out / f"windows_{split}.npz")
    data.scaler.to_json(out / "scaler.json")
    clean = {k: v for k, v in cfg.items() if not k.startswith("_")}
    (out / "config.yaml").write_text(yaml.safe_dump(clean, allow_unicode=True, sort_keys=False), encoding="utf-8")

    ev = cfg["eval"]
    quality = {z: zone_quality(g, base_columns(cfg), ev["theta_on"], ev["theta_off"], data.quality[z])
               for z, g in data.grids.items()}
    bounds = {}
    for z, g in data.grids.items():
        ts = g[S.TIMESTAMP]
        r = data.ranges[z]
        bounds[z] = {s: {"rows": list(getattr(r, s)), "from": ts.iat[getattr(r, s)[0]].isoformat(),
                         "to_exclusive": ts.iat[getattr(r, s)[1] - 1].isoformat()} for s in ("train", "val", "test")}
        bounds[z]["gap_steps"] = r.gap
        bounds[z]["test_dry_wet_cycles"] = quality[z]["dry_wet_cycles_test"] = count_dry_wet_cycles(
            g[S.SM].to_numpy()[r.test[0]:r.test[1]], ev["theta_on"], ev["theta_off"])
    manifest = {
        "dataset_version": cfg["data"]["dataset_version"],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": cfg["data"]["source"],
        "rule_version": sorted(tel[S.RULE_VERSION].dropna().astype(str).unique().tolist()) if S.RULE_VERSION in tel else None,
        "calibration_versions": sorted(tel[S.CALIBRATION_VERSION].dropna().astype(str).unique().tolist())
        if S.CALIBRATION_VERSION in tel else [],
        "calibration_by_zone": {str(z): sorted(g[S.CALIBRATION_VERSION].dropna().astype(str).unique().tolist())
                                for z, g in tel.groupby(S.ZONE_ID)} if S.CALIBRATION_VERSION in tel else {},
        "raw_rows": int(len(tel)), "irrigation_events": int(len(events)) if events is not None else 0,
        "light_column": cfg["features"]["light_column"],
        "features_lstm": feats, "scaler_columns": all_feature_columns(cfg),
        "lookback": cfg["windows"]["lookback"], "horizon": cfg["windows"]["horizon"],
        "split": bounds,
        "windows": {s: {"n": len(w), "natural_drying": int(w.masks["natural_drying"].sum()),
                        "irrigated": int(w.masks["irrigated"].sum())} for s, w in windows.items()},
        "quality": quality, "config_hash": config_hash(cfg), "git_commit": git_commit(),
        "notes": [],
    }
    if cfg["data"]["source"] == "public_mendeley":
        manifest["notes"] += [
            "Dataset công khai: ánh sáng là LDR theo % (light_pct), không phải lux.",
            f"irrigation_ml = phút bơm × {cfg['data']['public']['pump_flow_ml_per_min']} mL/phút (giả định).",
            "Chỉ dùng kiểm chứng pipeline; không phải độ chính xác của hệ thống thật."]
    write_manifest(out / "manifest.json", manifest)
    (out / "quality_report.json").write_text(json.dumps(quality, indent=2, ensure_ascii=False))
    (out / "quality_report.html").write_text(to_html(quality, f"Chất lượng {cfg['data']['dataset_version']}"),
                                            encoding="utf-8")
    print(json.dumps(manifest["windows"], indent=2))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
