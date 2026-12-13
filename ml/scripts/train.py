"""Train on Train, select configuration on Validation, and leave Test untouched.

python scripts/train.py --dataset ../data/processed/ds-sim-v0.1 --model rf --hpo
python scripts/train.py --dataset ../data/processed/ds-sim-v0.1 --model lstm --seeds 5
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

import _common  # noqa: F401
from irrigation_ml import schema as S
from irrigation_ml.dataset import fit_subset, make_windows
from irrigation_ml.io.write_dataset import read_grid
from irrigation_ml.scaling.scaler import MinMaxScaler
from irrigation_ml.serving.artifact import save_bundle
from irrigation_ml.splitting.time_split import SplitRanges
from irrigation_ml.training.hpo import grid_search
from irrigation_ml.training.trainer import fit_one, model_params, train_with_seeds, validate
from irrigation_ml.utils.config import DEFAULT_CONFIG_DIR, resolve_features
from irrigation_ml.utils.paths import git_commit, resolve

MODEL_CFG = {"baseline": ("baseline", "persistence", "lstm"), "rf": ("rf", "rf", "rf"),
             "lstm": ("lstm", "lstm", "lstm")}


def load_dataset(d: Path):
    cfg = yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8"))
    manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    grids = read_grid(d)
    ranges = {z: SplitRanges(tuple(b["train"]["rows"]), tuple(b["val"]["rows"]), tuple(b["test"]["rows"]),
                             int(b["gap_steps"])) for z, b in manifest["split"].items()}
    return cfg, manifest, grids, ranges, MinMaxScaler.from_json(d / "scaler.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model", choices=list(MODEL_CFG), required=True)
    ap.add_argument("--config-dir", default=str(DEFAULT_CONFIG_DIR))
    ap.add_argument("--hpo", action="store_true")
    ap.add_argument("--seeds", type=int, default=None, help="LSTM: number of seeds (default from lstm.yaml)")
    ap.add_argument("--out", default="artifacts/runs")
    a = ap.parse_args()

    dsdir = resolve(a.dataset)
    cfg, manifest, grids, ranges, scaler = load_dataset(dsdir)
    cfg_file, model_name, feat_key = MODEL_CFG[a.model]
    mcfg = yaml.safe_load((Path(a.config_dir) / f"{cfg_file}.yaml").read_text(encoding="utf-8"))
    cfg[cfg_file] = mcfg
    features = resolve_features(cfg, feat_key)
    win = make_windows(grids, ranges, features, cfg)
    del win["test"]   # Test is used only by evaluate.py after configuration is frozen
    train, val = fit_subset(win["train"], cfg), fit_subset(win["val"], cfg)
    print(f"train={len(train)}/{len(win['train'])} val={len(val)}/{len(win['val'])} "
          f"(excluding windows with irrigation in (t, t+H]) features={features}")

    params = model_params(mcfg)
    hpo_trials, seed_summary = None, None
    if a.hpo and mcfg.get("hpo_grid"):
        params, hpo_trials = grid_search(model_name, params, mcfg["hpo_grid"], features, scaler, train, val)
        print("HPO selected:", {k: params[k] for k in mcfg["hpo_grid"]})
    if model_name == "lstm":
        seeds = mcfg.get("seeds", [0])[: a.seeds] if a.seeds else mcfg.get("seeds", [0])
        if a.seeds and a.seeds > len(seeds):
            seeds = list(range(a.seeds))
        model, seed_summary = train_with_seeds(model_name, params, seeds, features, scaler, train, val, cfg)
    else:
        model = fit_one(model_name, params, features, scaler, train, val)
    metrics_val = validate(model, win["val"], cfg)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    version = f"{model_name}-{manifest['dataset_version']}-{stamp}"
    run = resolve(a.out) / version
    train_end = max(g[S.TIMESTAMP].iat[ranges[z].train[1] - 1] for z, g in grids.items())
    train_start = min(g[S.TIMESTAMP].iat[ranges[z].train[0]] for z, g in grids.items())
    meta = {
        "model_version": version, "model": model_name, "git_commit": git_commit(),
        "dataset_version": manifest["dataset_version"], "rule_version": manifest.get("rule_version"),
        "calibration_versions": manifest.get("calibration_versions"),
        "calibration_by_zone": manifest.get("calibration_by_zone", {}),
        "train_start": train_start.isoformat(), "train_end": train_end.isoformat(),
        "seed": int(model.params.get("seed", 0)), "params": model.params, "features": features,
        "n_train": len(train), "n_val": len(val), "metrics_val": metrics_val["overall"],
        "hpo_trials": hpo_trials, "seed_summary": seed_summary,
        "light_column": cfg["features"]["light_column"], "source": manifest["source"],
        "notes": manifest.get("notes", []),
    }
    if model_name == "lstm":
        meta["n_params"] = model.n_params()
    save_bundle(run, model, cfg, meta, int(cfg["windows"]["lookback"]), int(cfg["windows"]["horizon"]))
    (run / "metrics_val.json").write_text(json.dumps(metrics_val, indent=2, ensure_ascii=False))
    if model_name == "rf":
        imp = model.feature_importance(int(cfg["windows"]["lookback"]))
        top = dict(sorted(imp.items(), key=lambda kv: -kv[1])[:25])
        (run / "feature_importance.json").write_text(json.dumps(top, indent=2))
    if model_name == "lstm":
        (run / "learning_curve.json").write_text(json.dumps(model.history, indent=2))
        try:
            from irrigation_ml.evaluation.plots import learning_curve
            learning_curve(model.history, run / "learning_curve.png")
        except ImportError:
            pass
    o = metrics_val["overall"]
    print(f"VAL {model_name}: MAE={o['mae']:.3f} RMSE={o['rmse']:.3f} R2={o['r2']:.4f} "
          f"skill={o.get('skill_mae', float('nan')):.3f}  natural_drying MAE="
          f"{metrics_val['slices']['natural_drying'].get('mae', float('nan')):.3f}")
    if seed_summary:
        print(f"LSTM {len(seed_summary['seeds'])} seed: val MAE = {seed_summary['val_mae_mean']:.3f} ± "
              f"{seed_summary['val_mae_std']:.3f}")
    print(f"-> {run}")


if __name__ == "__main__":
    main()
