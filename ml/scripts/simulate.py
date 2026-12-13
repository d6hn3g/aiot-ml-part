"""Sinh dữ liệu giả lập (D2) ở định dạng CSV xuất từ server.

python scripts/simulate.py --out ../data/raw/sim
"""
import argparse
from pathlib import Path

import _common  # noqa: F401
from irrigation_ml.simulation.generate import generate
from irrigation_ml.utils.config import load_config
from irrigation_ml.utils.paths import resolve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../data/raw/sim")
    ap.add_argument("--config-dir", default=None)
    ap.add_argument("--days", type=int, default=None)
    a = ap.parse_args()
    cfg = load_config(a.config_dir)
    if a.days:
        cfg["simulation"]["days"] = a.days
    tel, irr = generate(cfg)
    out = resolve(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tel.to_csv(out / "telemetry.csv", index=False)
    irr.to_csv(out / "irrigations.csv", index=False)
    (out / "SOURCE.md").write_text(
        "# Dữ liệu giả lập\n\nSinh bằng `scripts/simulate.py` (configs/simulation.yaml). Chỉ dùng để kiểm chứng "
        "pipeline; KHÔNG trình bày như kết quả thực nghiệm. Cột `injected_fault` chỉ để kiểm thử.\n", encoding="utf-8")
    print(f"telemetry: {len(tel)} dòng, irrigations: {len(irr)} dòng -> {out}")


if __name__ == "__main__":
    main()
