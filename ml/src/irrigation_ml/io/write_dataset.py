"""Ghi dataset có phiên bản: grid_5min.parquet, windows_*.npz, scaler.json, manifest.json."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .. import schema as S


def write_grid(grids: dict[str, pd.DataFrame], path: Path) -> pd.DataFrame:
    df = pd.concat(grids.values(), ignore_index=True)
    try:
        df.to_parquet(path, index=False)
    except Exception:  # pyarrow chưa cài -> CSV
        path = path.with_suffix(".csv")
        df.to_csv(path, index=False)
    return df


def write_windows(ws, path: Path) -> None:
    np.savez_compressed(path, X=ws.X, y=ws.y, sm_t=ws.sm_t, t_index=ws.t_index,
                        timestamp=ws.timestamp.astype("datetime64[s]").astype(np.int64) if np.issubdtype(ws.timestamp.dtype, np.datetime64) else ws.timestamp,
                        segment_id=ws.segment_id, zone_id=ws.zone_id.astype(str),
                        features=np.array(ws.features), **{f"mask_{k}": v for k, v in ws.masks.items()})


def write_manifest(path: Path, manifest: dict) -> None:
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def read_grid(dataset_dir: Path) -> dict[str, pd.DataFrame]:
    p = dataset_dir / "grid_5min.parquet"
    df = pd.read_parquet(p) if p.exists() else pd.read_csv(dataset_dir / "grid_5min.csv")
    df[S.TIMESTAMP] = pd.to_datetime(df[S.TIMESTAMP], utc=True)
    return {str(z): g.reset_index(drop=True) for z, g in df.groupby(S.ZONE_ID, sort=True)}
