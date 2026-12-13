# `ml/` – Dự báo độ ẩm đất t+30 phút (irrigation_ml)

Mã nguồn phần AI theo `PROJECT_STRUCTURE.md` mục 5. Bài toán là **hồi quy SM tại t+6 bước
(30 phút)** từ cửa sổ **L = 6** bước 5 phút. Gói này **không** phân loại bơm bật/tắt và **không**
tự phát lệnh tưới. Server gọi `Predictor`, sau đó quyết định đi qua `decision` → `safety_gate` → lệnh.

## Cài đặt và chạy nhanh

```bash
cd ml
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[all]"            # hoặc: pip install -e ".[lstm,plots,dev]"
make test                          # test rò rỉ, scaler, cửa sổ, khuyết, serving parity, quyết định, metric

# Chạy thử toàn bộ đường ống trên dữ liệu giả lập (chưa cần phần cứng)
python3 scripts/simulate.py --out ../data/raw/sim
python3 scripts/make_dataset.py --source export_csv --telemetry ../data/raw/sim/telemetry.csv \
    --irrigations ../data/raw/sim/irrigations.csv --version ds-sim-v0.1
python3 scripts/quality_report.py --dataset ../data/processed/ds-sim-v0.1
python3 scripts/train.py --dataset ../data/processed/ds-sim-v0.1 --model baseline
python3 scripts/train.py --dataset ../data/processed/ds-sim-v0.1 --model rf --hpo
python3 scripts/train.py --dataset ../data/processed/ds-sim-v0.1 --model lstm --seeds 5
python3 scripts/evaluate.py --dataset ../data/processed/ds-sim-v0.1 --runs artifacts/runs/* --split val
# Sau khi chốt cấu hình (đóng băng): Test MỘT lần, rồi đóng gói
python3 scripts/evaluate.py --dataset ../data/processed/ds-sim-v0.1 --runs artifacts/runs/<run> --split test
python3 scripts/export_bundle.py --run artifacts/runs/<run> --version model-v0.1
python3 scripts/shadow_replay.py --bundle artifacts/models/model-v0.1 --telemetry ... --zone zone_2 --from ... --to ...
```

**Dataset công khai 97 ngày** (Mendeley `8h6s8y3gz2`): đặt CSV vào
`data/external/mendeley_8h6s8y3gz2/` rồi chạy
`python3 scripts/make_dataset.py --source public_mendeley --override configs/public_mendeley.yaml --public-path <file.csv>`.
Tên cột trong `configs/public_mendeley.yaml` được lấy theo Bảng 5 của báo cáo tuần 10. Nếu file thật
đặt tên khác thì sửa ở đó, không cần sửa mã.

## Luồng xử lý

```
load_* → schema → time_grid (lưới 5', nhãn mép phải) → outliers (ngưỡng vật lý → NaN)
→ quality (step > 20 điểm, flat-line, cờ server → GOOD/INVALID) → gaps (nội suy ≤ 2 mẫu)
→ segments → features → time_split 70/15/15 + gap 11 → scaler.fit(Train)
→ sliding_window L=6 H=6 → persistence / RF / LSTM → chọn trên Val → Test 1 lần → bundle
```

`preprocessing/pipeline.py::prepare_grid` là **hàm tiền xử lý duy nhất**. `make_dataset.py` và
`serving/Predictor` đều gọi nó, và cả hai dùng chung `windowing.input_valid_mask` để quyết định
cửa sổ nào hợp lệ. `test_serving_parity.py` kiểm tra điều đó: Predictor chỉ nhận lịch sử thô tới
thời điểm t mà vẫn cho kết quả khớp đường huấn luyện tới 1e-4 (với cả RF và LSTM).

## Các quyết định thiết kế quan trọng (khác báo cáo tuần 10)

| Chủ đề | Cách làm ở đây | Lý do |
|---|---|---|
| Bài toán | Hồi quy SM_{t+6}; mọi mô hình học Δ = SM_{t+6} − SM_t rồi cộng lại | Không bắt chước bộ điều khiển hai ngưỡng |
| Đặc trưng | `sm, T, RH, ánh sáng, irrigation_ml, hour_sin, hour_cos, delta_sm` (8). **Không có `sm_rise_12`** | `sm_rise_12` mã hóa lại trạng thái chu trình bơm |
| Ánh sáng | `lux` (BH1750) cho hệ thống thật; dataset công khai dùng `light_pct` (LDR %), cấu hình qua `features.light_column` | Không trộn % với lux |
| Nội suy | ≤ 2 mẫu, đặt một chỗ (`quality.yaml`), dùng chung cho train và serve; chỉ nội suy khi có điểm thật ở cả hai phía | Tránh lệch train/serve |
| Mốc t, nhãn | Mốc t và SM_{t+6} phải là số đo thật, không được nội suy | Nội suy tại t sẽ cần điểm t+1, tức là rò rỉ |
| Quy tắc chất lượng | Step anomaly và flat-line chỉ nhìn quá khứ | Lịch sử bị cắt tại t vẫn cho cùng kết quả |
| Lưới 5 phút | Ô gán nhãn **mép phải** (`(t−5', t]`), dung sai 30 s | Gộp dữ liệu 1 phút không lấy thông tin sau t |
| Tập học | Train/Val dùng để học và chọn mô hình **bỏ cửa sổ có tưới trong (t, t+6]** (`windows.fit_exclude_future_irrigation`) | Nhãn của các cửa sổ đó chứa tác động của lệnh mà luật ngưỡng phát sau t. Giữ lại thì mô hình học "SM không bao giờ xuống dưới 40,5". Tưới đã xảy ra trước t vẫn là đặc trưng |
| Lọc theo nhãn bơm | **Không** bỏ mẫu dựa trên nhãn bơm. Nhãn chỉ dùng cho đặc trưng tưới quá khứ và mặt nạ đánh giá | Không loại mẫu theo kết quả |
| Chia tập | Theo thời gian, từng vùng, 70/15/15, gap = L+H−1 = 11; mỗi cửa sổ nằm trọn trong một tập; có `rolling_origin` | Chống rò rỉ |
| Scaler | Min-Max fit trên các dòng Train; không clip; chỉ số luôn tính lại theo % | |
| Baseline quyết định | `decision/hysteresis.py`: **luật hai ngưỡng có trễ** (bật ≤ 40,5 %, tắt ≥ 50 %, đặt trong `eval.yaml`). Chế độ THRESHOLD kích hoạt bằng SM_t, chế độ AI kích hoạt bằng ŷ_{t+6}, và cả hai **dừng theo SM đo được** | Một đoạn mã dùng chung cho server, bộ giả lập và phần đánh giá |
| Shadow | `decision.decide(..., run_mode="shadow")` ghi lại quyết định AI nhưng `issue_command=False` | Chạy shadow trước, active sau pilot |
| safety_gate | `decision/safety_gate.py` là hàm thuần (409 khi có lệnh đang chạy hoặc đang nghỉ thấm, 400 khi vi phạm an toàn) | Server import, khóa vẫn nằm ở server |

## Đánh giá

`evaluate.py` báo cáo MAE, RMSE, R², skill so với persistence, cùng các lát cắt `natural_drying`
(tiêu chí chính) và `irrigated` (báo riêng, không diễn giải là "dự báo nếu không tưới"), theo vùng ẩm
(khô/trung gian/ẩm và gần ngưỡng), theo giờ. Phần quyết định gồm:

- **Kích hoạt**: tại t, câu hỏi là "trong 30 phút tới SM có chạm θ_on không?". So sánh luật
  (`should_start(SM_t)`) với mô hình (`should_start(ŷ)`), trên các cửa sổ có đầu vào không tưới.
- **Thời điểm bật đợt tưới**: chạy cùng `HysteresisPolicy` trên chuỗi, đo mô hình bật sớm hơn luật bao nhiêu phút.

Đánh giá vòng hở không đo được tiết kiệm nước. Việc đó thuộc thí nghiệm đối chứng (D5).

## Kết quả chạy thử trên dữ liệu GIẢ LẬP (chỉ để kiểm chứng đường ống)

Dữ liệu: 75 ngày × 2 vùng, sinh bằng luật hai ngưỡng có trễ kèm tưới ngẫu nhiên, có chèn lỗi.
Test chạy một lần: 6 155 cửa sổ.

| Mô hình | MAE | RMSE | Skill | MAE natural_drying | MAE gần ngưỡng |
|---|---|---|---|---|---|
| Persistence | 0,588 | 0,911 | 0 | 0,376 | 0,639 |
| RF (flatten 6×9) | 0,401 | 0,709 | 0,319 | 0,222 | 0,472 |
| LSTM 1×32 (5 409 tham số, 3 seed: val MAE 0,2123 ± 0,0001) | 0,391 | 0,698 | 0,334 | 0,212 | 0,460 |

Kích hoạt (θ_on = 40,5): luật SM_t đạt F1 0,06; LSTM đạt F1 0,46; RF đạt F1 0,43. Trung bình, mô hình
bật đợt tưới sớm hơn luật khoảng 12 phút. Chạy shadow 2 ngày: 88 % mốc có dự báo (phần còn lại bị từ
chối với mã IN_SOAK hoặc GAP_TOO_LONG), 0 lệnh phát ra, P95 ≈ 70 ms.
**Đây là số liệu giả lập, không được trình bày như kết quả thực nghiệm.**

## Cấu trúc

```
configs/   data, quality, features, windows, split, baseline, rf, lstm, eval, serving, simulation, public_mendeley
src/irrigation_ml/
  schema.py           tên cột, enum cờ, ánh xạ VALID→GOOD
  io/                 load_export_csv, load_postgres, load_public (Mendeley), write_dataset
  simulation/         weather, soil_dynamics, controller_sim (dùng hysteresis), faults, generate
  preprocessing/      time_grid, outliers, quality, gaps, segments, pipeline (nguồn duy nhất)
  features/           time_features, dynamics, irrigation_features, builder
  windowing/          sliding_window (input_valid_mask dùng chung), labels, masks
  splitting/          time_split, rolling_origin
  scaling/            scaler (Min-Max JSON)
  models/             base, persistence, random_forest, lstm (PyTorch), registry
  training/           seed, trainer (nhiều seed), hpo (lưới nhỏ, chỉ dùng Val)
  evaluation/         metrics, bands, slices, decision_metrics, compare, report, plots
  decision/           hysteresis, policy (shadow/active, fallback), safety_gate
  serving/            contract, validators, artifact, predictor
  dataset.py          dựng lưới theo vùng, chia tập, scaler, cửa sổ, fit_subset
scripts/   simulate, make_dataset, quality_report, train, evaluate, export_bundle, shadow_replay
tests/     test_no_leakage, test_scaler_train_only, test_windows, test_persistence, test_gap_policy,
           test_serving_parity, test_quality, test_decision, test_load_public
```

## Việc còn lại

- Chạy trên dataset Mendeley thật. Môi trường dựng mã không tải được file, và tên cột cần đối chiếu với file thật.
- `notebooks/` chưa có. Các script đã tạo đủ bảng và hình (`reports/`).
- Phía server: `prediction_service` dựng `InputWindow` từ `measurements_processed` (≥ 300 mốc) và
  `irrigation_events` (≥ 720 phút), gọi `Predictor`, rồi đưa kết quả vào `decision.decide` và `check_safety`.
- Độ trễ hiện khoảng 70 ms (P95), gần ngân sách 100 ms. Nếu server chậm hơn, có thể giảm `serving.history_steps`
  (tối thiểu bằng cap 720 phút / 5 cộng L cộng flat-line K).
