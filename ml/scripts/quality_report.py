"""In báo cáo chất lượng của một dataset đã dựng (đọc quality_report.json + manifest)."""
import argparse
import json

import _common
from irrigation_ml.utils.paths import resolve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    d = resolve(ap.parse_args().dataset)
    m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    for z, q in m["quality"].items():
        print(f"== {z}: {q['start']} → {q['end']} ({q['rows_grid']} mốc)")
        print(f"   thiếu trước nội suy: { {k: round(v * 100, 2) for k, v in q['missing_rate_before_interp'].items()} } %")
        print(f"   segment: {q['n_segments']} (trung vị {q['segment_len_median']:.0f} mốc), "
              f"ngoài segment: {q['rows_outside_segments']}")
        print(f"   chu kỳ khô–ướt: {q['dry_wet_cycles']} (test: {q.get('dry_wet_cycles_test')}), "
              f"ô tưới: {q['irrigation_cells']}, ô tưới không rõ lượng: {q['irrigation_unknown_cells']}")
        print(f"   ngoại lai vật lý: {q.get('physical_outliers')}, step: {q.get('step_anomaly')}, "
              f"flat-line: {q.get('flatline')}")
    print("cửa sổ:", m["windows"])


if __name__ == "__main__":
    main()
