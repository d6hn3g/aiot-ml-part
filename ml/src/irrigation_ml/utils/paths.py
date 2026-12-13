from __future__ import annotations

import subprocess
from pathlib import Path

ML_ROOT = Path(__file__).resolve().parents[3]


def resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (ML_ROOT / p).resolve()


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ML_ROOT,
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"
