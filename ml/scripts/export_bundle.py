"""Đóng gói artifact có phiên bản + MODEL_CARD. Yêu cầu đã chạy Test một lần.

python scripts/export_bundle.py --run artifacts/runs/lstm-... [--version model-v0.1]
"""
import argparse
import json
import shutil

import _common  # noqa: F401
from irrigation_ml.utils.paths import resolve

CARD = """# MODEL CARD – {model_version}

**Mục đích**: dự báo chỉ số ẩm đất tương đối SM tại t+30 phút (H = 6 bước 5 phút) từ cửa sổ
{lookback} bước gần nhất, để chế độ AI so ngưỡng bật θ_on của luật hai ngưỡng có trễ.
Mô hình KHÔNG phát lệnh: server -> decision -> safety_gate -> lệnh.

| Mục | Giá trị |
|---|---|
| Mô hình | {model} ({n_params}) |
| Đặc trưng | {features} |
| Dataset | {dataset_version} (nguồn: {source}) |
| rule_version | {rule_version} |
| calibration_version huấn luyện | {calibration_versions} |
| Train | {train_start} → {train_end} |
| Seed | {seed} |
| Validation MAE / RMSE | {val_mae:.3f} / {val_rmse:.3f} % |
| Test MAE / RMSE / skill | {test_mae:.3f} / {test_rmse:.3f} % / {test_skill:.3f} |
| Test MAE natural_drying | {test_nd:.3f} % |
| Test MAE gần ngưỡng | {test_near:.3f} % |

## Giới hạn và điều kiện không dùng
- Không dùng cho đất, cây, đầu dò, vị trí/độ sâu cắm khác, hoặc calibration_version khác
  bản huấn luyện (Predictor tự từ chối CALIBRATION_MISMATCH).
- Cửa sổ có tưới (`irrigated`) được báo cáo riêng; không diễn giải là "dự báo nếu không tưới".
- Predictor từ chối khi: thiếu cột, mốc cuối thiếu/lỗi, cửa sổ ngắt > 2 mẫu, dữ liệu cũ,
  tưới không rõ lượng trong cửa sổ, đang nghỉ thấm, đặc trưng xa dải Train.
{notes}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--version")
    ap.add_argument("--out", default="artifacts/models")
    a = ap.parse_args()
    run = resolve(a.run)
    if not (run / "metrics_test.json").exists():
        raise SystemExit("Chưa có metrics_test.json: chạy evaluate.py --split test (một lần) trước khi đóng gói.")
    meta = json.loads((run / "metadata.json").read_text(encoding="utf-8"))
    test = json.loads((run / "metrics_test.json").read_text(encoding="utf-8"))
    version = a.version or meta["model_version"]
    dst = resolve(a.out) / version
    shutil.copytree(run, dst, dirs_exist_ok=True)
    if a.version:
        meta["model_version"] = version
        (dst / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    feats = json.loads((run / "features.json").read_text())
    notes = "\n".join(f"- {n}" for n in meta.get("notes", []))
    (dst / "MODEL_CARD.md").write_text(CARD.format(
        model_version=version, lookback=feats["lookback"], model=meta["model"],
        n_params=f"{meta['n_params']} tham số" if meta.get("n_params") else "-",
        features=", ".join(meta["features"]), dataset_version=meta["dataset_version"], source=meta.get("source"),
        rule_version=meta.get("rule_version"), calibration_versions=meta.get("calibration_versions"),
        train_start=meta["train_start"], train_end=meta["train_end"], seed=meta["seed"],
        val_mae=meta["metrics_val"]["mae"], val_rmse=meta["metrics_val"]["rmse"],
        test_mae=test["overall"]["mae"], test_rmse=test["overall"]["rmse"],
        test_skill=test["overall"].get("skill_mae", float("nan")),
        test_nd=test["slices"]["natural_drying"].get("mae", float("nan")),
        test_near=test["bands"]["near_threshold"].get("mae", float("nan")),
        notes=("\n## Ghi chú dữ liệu\n" + notes) if notes else ""), encoding="utf-8")
    print(f"-> {dst}")


if __name__ == "__main__":
    main()
