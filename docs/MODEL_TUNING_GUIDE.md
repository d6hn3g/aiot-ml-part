# Hướng dẫn tham số và điều chỉnh quá trình học

Tài liệu này mô tả các tham số hiện có trong `ml/` để huấn luyện mô hình dự báo độ ẩm đất. Mục tiêu của pipeline là **hồi quy `sm_pct` tại t+30 phút** từ 6 bước lịch sử, mỗi bước 5 phút. Mô hình không phân loại trạng thái bật/tắt bơm.

## Các chỉ số đánh giá và cách đọc kết quả

Metric được tính sau khi đổi dự báo về đơn vị `sm_pct` (điểm phần trăm), không phải trên tensor đã scale. Các trường metric nằm trong JSON của run và báo cáo evaluate:

| Metric | Ý nghĩa | Cách sử dụng |
|---|---|---|
| `mae` | Trung bình độ lớn sai số tuyệt đối, đơn vị điểm phần trăm SM. | Chỉ số dễ diễn giải, ít bị một số lỗi cực lớn chi phối hơn RMSE. |
| `rmse` | Căn trung bình bình phương sai số, cùng đơn vị. | Nhạy với lỗi lớn; dùng để nhận biết đuôi sai số nặng. |
| `r2` | Mức sai số tương đối so với dự đoán hằng bằng trung bình của nhãn. | Không dùng một mình; có thể cao dù sai số ở vùng gần ngưỡng còn đáng kể. |
| `skill_mae` | `1 - MAE_model / MAE_persistence`; persistence dự đoán SM hiện tại. | Dương nghĩa là tốt hơn persistence trên cùng tập/mặt nạ; 0 bằng baseline, âm kém hơn. |
| `bias` / `mbe` | Trung bình sai số có dấu `y_pred - y_true`, đơn vị điểm phần trăm. Hai khóa cùng giá trị để giữ tương thích và nêu rõ MBE. | Dương là dự báo cao trung bình; âm là dự báo thấp. Xem cùng MAE để tránh các lỗi trái dấu triệt tiêu. |
| `p95_abs_error` | Phân vị 95% của `abs(y_pred-y_true)`. | Cho biết ngưỡng sai số mà khoảng 95% mẫu không vượt quá; phù hợp theo dõi các tình huống xấu nhưng không cực đoan nhất. |
| `max_abs_error` | Sai số tuyệt đối lớn nhất. | Dùng cảnh báo/điều tra điểm bất thường; rất nhạy với một mẫu lỗi hoặc outlier. |
| `n` | Số mẫu trong metric hoặc lát cắt. | Luôn xem cùng metric; lát cắt nhỏ làm kết quả kém ổn định. |

`p95_abs_error`, `max_abs_error` và `mbe` được tính cho toàn bộ metric phân nhóm (overall, natural drying, irrigated, các dải SM và khung giờ); bảng so sánh model đưa các chỉ số overall cùng P95 của hai lát cắt chính vào `comparison.csv/.md`.

**Không thêm MAPE mặc định cho bài toán này.** SM có thể tiến gần hoặc bằng 0 trong dải vật lý hợp lệ; chia sai số cho nhãn khi đó làm phần trăm sai số mất ổn định hoặc không xác định. MAE/RMSE/P95 theo điểm phần trăm SM phù hợp và dễ so sánh hơn. Nếu sau này cần metric tương đối, cần định nghĩa rõ cách xử lý mẫu gần 0 và báo riêng, không thay metric chính.

### Đọc lại số liệu validation trong tài liệu tổng hợp

Trong báo cáo `ds-sim-v0.1_val`, LSTM có MAE tổng `0.3686` trên **6.206** cửa sổ validation; MAE `natural_drying` là `0.2101` trên 5.278 cửa sổ. Metadata run cho thấy `seed_summary` MAE trung bình `0.2122 ± 0.0003` được tính trên **5.587** cửa sổ validation dùng để chọn seed sau khi bỏ cửa sổ có tưới trong `(t, t+H]` (`fit_subset`). Vì hai số đo trên các tập/mặt nạ khác nhau nên không phải mâu thuẫn và không phải bằng chứng tính trên dữ liệu đã scale. `±0.000` trong báo cáo làm tròn 3 chữ số; độ lệch chuẩn thật là khoảng `0.000299`, không phải đúng bằng 0.

Các tệp báo cáo đã sinh trước khi thêm P95/Max/MBE là snapshot cũ. Chạy lại `evaluate.py --split val` để tạo báo cáo mới có các cột này; không cần huấn luyện lại nếu model/dataset không đổi.

## 1. Trọng số mô hình và tham số cấu hình

**Trọng số (weights)** là các giá trị nội bộ được thuật toán tự học từ tập Train:

- LSTM: trọng số các cổng trong LSTM và lớp đầu ra tuyến tính. Chúng được cập nhật bằng Adam để giảm sai số MSE.
- Random Forest (RF): các ngưỡng chia nhánh và giá trị dự đoán trong các lá cây được học khi dựng rừng.
- Persistence: không có trọng số cần học; dự báo mặc định bằng giá trị SM hiện tại.

Thông thường không chỉnh tay trọng số. Người dùng điều chỉnh **hyperparameter** để kiểm soát độ phức tạp, tốc độ học và khả năng khái quát; sau đó huấn luyện lại để mô hình tự tìm trọng số mới. Tham số đang lưu trong `model_info.json` và metadata của từng run.

## 2. Tham số LSTM

Giá trị mặc định và lưới HPO lấy từ [`configs/lstm.yaml`](./configs/lstm.yaml).

| Tham số | Mặc định | Tác dụng | Khi tăng/giảm |
|---|---:|---|---|
| `hidden_size` | 32 | Số đơn vị ẩn trong mỗi lớp LSTM; quyết định dung lượng biểu diễn chuỗi. | Tăng có thể học quan hệ phức tạp hơn nhưng tăng thời gian và nguy cơ overfit. Giảm giúp mô hình gọn hơn, nhưng có thể underfit. |
| `num_layers` | 1 | Số lớp LSTM xếp chồng. | Thêm lớp tăng khả năng học đặc trưng theo tầng, đồng thời làm mô hình khó tối ưu hơn trên dữ liệu nhỏ. |
| `dropout` | 0.0 | Tỷ lệ kết nối/đầu ra bị bỏ ngẫu nhiên trong huấn luyện để regularize. | Tăng thường giúp giảm overfit; quá cao khiến mô hình học kém. Trong mã, dropout bên trong LSTM chỉ có tác dụng khi `num_layers > 1`; dropout ở đầu ra vẫn được áp dụng. |
| `lr` | 0.001 | Learning rate của Adam, tức kích thước bước cập nhật trọng số. | Quá cao có thể khiến validation loss dao động hoặc không hội tụ; quá thấp khiến học chậm. |
| `batch_size` | 256 | Số cửa sổ dùng để tính mỗi bước cập nhật gradient. | Batch lớn thường ổn định hơn nhưng cần nhiều bộ nhớ; batch nhỏ cập nhật nhiễu hơn và có thể chậm hơn. |
| `max_epochs` | 100 | Số epoch tối đa đi qua toàn bộ tập Train. | Tăng chỉ hữu ích nếu validation còn cải thiện; early stopping vẫn có thể dừng trước giới hạn. |
| `patience` | 10 | Số epoch liên tiếp được phép không cải thiện validation loss trước khi dừng. | Tăng cho phép chờ lâu hơn; giảm giúp dừng sớm hơn, nhưng có thể bỏ lỡ cải thiện muộn. |
| `seeds` | `[0,1,2,3,4]` | Các seed để khởi tạo và huấn luyện nhiều lần. Pipeline báo cáo MAE trung bình/độ lệch chuẩn và lưu seed tốt nhất theo validation. | Thêm seed không tăng dung lượng của một mô hình; nó giúp đánh giá độ nhạy với khởi tạo và chọn run ổn định hơn, đổi lại tốn thời gian. |
| `target` | `delta` | LSTM học thay đổi SM `SM(t+30)-SM(t)` đã chuẩn hóa theo dải Train, rồi cộng lại SM hiện tại để ra dự báo. | Đây là định nghĩa mục tiêu hiện tại, không phải tham số độ phức tạp. Không nên đổi nếu chưa sửa đồng bộ code và kiểm thử. |

### Lưới HPO LSTM hiện tại

Trong `lstm.yaml`, `hpo_grid` thử:

- `hidden_size`: 16 hoặc 32
- `num_layers`: 1 hoặc 2
- `dropout`: 0.0 hoặc 0.1

Đây là lưới nhỏ để bắt đầu, gồm 8 tổ hợp. Khi chạy `--hpo`, mỗi tổ hợp được chọn theo MAE validation; sau đó nếu là LSTM, mô hình được huấn luyện lại qua các seed đã cấu hình. HPO không tự điều chỉnh `lr`, `batch_size`, `max_epochs` hoặc `patience`.

## 3. Tham số Random Forest

Giá trị mặc định và lưới HPO lấy từ [`configs/rf.yaml`](./configs/rf.yaml).

| Tham số | Mặc định | Tác dụng | Khi tăng/giảm |
|---|---:|---|---|
| `n_estimators` | 200 | Số cây trong rừng. | Nhiều cây thường làm dự đoán ổn định hơn nhưng tăng thời gian/bộ nhớ; lợi ích thường giảm dần. |
| `min_samples_leaf` | 5 | Số mẫu tối thiểu cần có tại một lá. | Tăng làm cây bớt chi tiết, thường giảm overfit nhưng có thể tăng bias; giảm cho cây học chi tiết hơn và dễ overfit. |
| `max_depth` | `null` | Độ sâu tối đa của mỗi cây; `null` cho phép cây tiếp tục chia theo điều kiện của thuật toán. | Giới hạn độ sâu để giảm độ phức tạp/overfit; độ sâu quá thấp có thể underfit. |
| `max_features` | 0.5 | Tỷ lệ đặc trưng được xét khi tìm phép chia tại mỗi nút. | Tỷ lệ thấp tăng tính khác nhau giữa cây; tỷ lệ cao cho mỗi cây xem nhiều tín hiệu hơn. Cần so sánh trên validation. |
| `input` | `flatten` | Cách chuyển cửa sổ 6 bước thành bảng cho RF. `flatten` giữ mọi đặc trưng ở cả 6 bước; `compact` dùng đặc trưng tại t và 5 độ trễ SM. | Đây là lựa chọn biểu diễn đầu vào, không phải số trọng số. `compact` ít cột hơn nhưng bỏ lịch sử đầy đủ của các biến khác. |
| `seed` | 42 | Seed của RF, giúp tái lập phép lấy mẫu/ngẫu nhiên trong quá trình dựng cây. | Đổi seed để kiểm tra độ ổn định; không phải tham số tăng chất lượng mặc nhiên. |
| `n_jobs` | -1 | Số luồng khi huấn luyện; `-1` dùng các lõi khả dụng. | Chủ yếu ảnh hưởng tốc độ, không nhằm tăng khả năng học. Khi phục vụ một dự báo nhỏ, mã chuyển sang một luồng. |
| `target` | `delta` | RF học `SM(t+30)-SM(t)` rồi cộng lại SM hiện tại. | Định nghĩa mục tiêu, không phải hyperparameter để tìm tự do. |

### Lưới HPO RF hiện tại

- `n_estimators`: 100 hoặc 300
- `min_samples_leaf`: 2, 5 hoặc 10
- `max_depth`: `null` hoặc 12

Tổng cộng có 12 tổ hợp. `max_features` và `input` không nằm trong lưới hiện tại, vì vậy `--hpo` không tự tìm giá trị cho hai tham số này.

## 4. Đặc trưng và tham số dữ liệu ảnh hưởng đến việc học

Những yếu tố sau không phải trọng số, nhưng ảnh hưởng trực tiếp tới thông tin mà mô hình nhận được và nhãn dùng để học.

| Tệp / tham số | Mặc định | Ảnh hưởng |
|---|---|---|
| [`configs/features.yaml`](./configs/features.yaml), `lstm` | 8 đặc trưng: `sm_pct`, `temp_c`, `rh_pct`, ánh sáng, `irrigation_ml`, `hour_sin`, `hour_cos`, `delta_sm` | Chọn tín hiệu đầu vào. LSTM cần các đặc trưng có sẵn tại thời điểm dự báo; không thêm trường rò rỉ thông tin tương lai. |
| `rf` trong `features.yaml` | 9 đặc trưng, gồm 8 trường trên và `minutes_since_irrigation` | RF có thêm khoảng thời gian kể từ lần tưới gần nhất. Đặc trưng được tính trong pipeline, không cần có sẵn dưới dạng cột CSV. |
| `light_column` | `lux` | Hệ thống thật dùng lux. Với dataset public, cấu hình đổi sang `light_pct`; không trộn phần trăm LDR với lux. |
| [`configs/windows.yaml`](./configs/windows.yaml), `lookback` | 6 bước = 30 phút | Tăng lookback cung cấp lịch sử dài hơn và làm đầu vào RF/LSTM lớn hơn; có thể tăng độ phức tạp và giảm số cửa sổ hợp lệ. |
| `horizon` | 6 bước = 30 phút | Xác định thời điểm của nhãn dự báo. Đổi horizon là đổi bài toán và cần tạo lại dataset, huấn luyện, đánh giá và kiểm thử serving. |
| `fit_exclude_future_irrigation` | `true` | Loại khỏi Train/Validation các cửa sổ có tưới trong tương lai dự báo, để học biến động SM nếu không có lần tưới mới. Không nên tắt nếu vẫn muốn giữ đúng cách diễn giải mô hình hiện tại. |
| [`configs/split.yaml`](./configs/split.yaml), `train` / `val` / `test` | 0.70 / 0.15 / 0.15 | Chia theo thời gian để hạn chế rò rỉ. Test được giữ lại để đánh giá cuối, không dùng chọn hyperparameter. |
| `gap_steps` | 11 | Khoảng cách giữa các đoạn split, tránh cửa sổ đầu vào/nhãn vắt qua ranh giới tập. Phải phù hợp với lookback và horizon. |
| [`configs/quality.yaml`](./configs/quality.yaml) | giới hạn vật lý, nội suy tối đa 2 mẫu và kiểm tra lỗi | Quyết định mẫu cảm biến nào được giữ, loại hoặc nội suy. Sửa các ngưỡng có thể làm thay đổi đáng kể tập cửa sổ được học. |

Pipeline chuẩn hóa đặc trưng bằng Min-Max scaler fit trên **Train** (không dùng Validation/Test để fit scaler). Mô hình hiện học biến thiên `delta` so với SM tại t, vì vậy không được nhầm scaler đầu vào với việc đổi đơn vị/hiệu chuẩn cảm biến.

## 5. Lựa chọn lọc dữ liệu phù hợp với dự án

**Khuyến nghị: giữ bộ lọc chất lượng nhân quả hiện có trong `quality.yaml` và `preprocessing/`; không áp median filter toàn cục, không xóa toàn bộ đoạn có biến động mạnh, và không dùng MAPE để quyết định lọc.** Lý do là sản phẩm cần dự báo chuỗi tại t và phải dùng cùng quy tắc trong huấn luyện lẫn serving; làm mượt bằng dữ liệu tương lai hoặc loại mọi biến động có thể gây rò rỉ và xóa mất đáp ứng tưới thật.

Thứ tự hiện tại trong `prepare_grid` phù hợp với bài toán:

1. Cờ cảm biến khác `VALID` làm SM thành thiếu; ngưỡng vật lý ngoài dải chuyển thành `NaN`, không thay bằng 0 hay giá trị gần nhất.
2. Dữ liệu được gom về lưới 5 phút; sau đó kiểm tra bước nhảy SM lớn hơn 20 điểm khi không có tưới và đoạn flat-line 24 bước. Các luật này chỉ nhìn quá khứ. Bước nhảy trùng ô tưới đã biết/không rõ được giữ để tránh xóa đáp ứng tưới.
3. Chỉ nội suy khoảng thiếu bên trong có tối đa 2 ô liên tiếp và có quan sát ở cả hai phía. Khoảng dài hơn, khoảng ở đầu/cuối chuỗi không nội suy; segment và bộ tạo cửa sổ sẽ ngăn mẫu vượt qua gap.
4. Mốc neo t và nhãn SM tại t+H vẫn bắt buộc là quan sát thật. Các giá trị nội suy ngắn chỉ có thể hỗ trợ bối cảnh lịch sử, không thể trở thành mốc dự báo hoặc nhãn.
5. Khi học/chọn trên Train và Validation, chỉ loại cửa sổ có tưới trong tương lai `(t, t+H]`. Tưới đã xảy ra trước hoặc tại t vẫn được giữ dưới dạng `irrigation_ml`, vì đó là thông tin hợp lệ cho dự báo. Đánh giá đầy đủ vẫn giữ các lát cắt, báo riêng `natural_drying` và `irrigated`.

Đây là lựa chọn cân bằng giữa loại bỏ lỗi đo và giữ động học thật, đồng thời nhất quán với Predictor. Không dùng rolling median hoặc centered smoothing để thay dữ liệu trước khi chia tập: chúng có thể dùng điểm tương lai. Không loại bỏ mọi sample tưới khỏi dataset: điều đó làm mất bối cảnh cần thiết và không tương đương mục tiêu “không có lần tưới mới trong horizon”.

Lát `irrigated` là cửa sổ có sự kiện tưới trong phạm vi lịch sử + horizon; `natural_drying` loại cửa sổ có tưới hoặc soak. Dữ liệu hiện không có nhãn mưa. Do đó không gọi `irrigated` là lát “mọi pha chủ động (tưới/mưa)”, không tự tạo cờ mưa giả, và không gộp các mẫu biến động mạnh vào một lớp nếu chưa có nhãn đáng tin cậy. Nếu sau này thu được lượng mưa, hãy thêm cột đo/nhãn có timestamp và đánh giá thành lát riêng.

Các ngưỡng physical/step/flat-line nên thay đổi chỉ khi có dữ liệu cảm biến đã gán nhãn tốt hoặc bằng chứng từ các lỗi bị loại sai. Dùng `quality_report` để kiểm tra số outlier, step anomaly, flat-line, missing và cửa sổ còn lại; không nới lọc chỉ để làm metric đẹp. Hãy lưu mỗi biến thể với dataset version/config riêng và so sánh trên cùng split thời gian.

### Các đề xuất tối ưu trong tài liệu tổng hợp: áp dụng theo thứ tự

- **Áp dụng ngay:** báo cáo MBE (`bias` đã có, nay bổ sung khóa `mbe`), P95 absolute error và max absolute error; giữ MAE/RMSE/R²/skill và metric phân lát. Dùng P95/max để nhận ra đuôi sai số nhưng cần truy ngược bản ghi và quality report trước khi quyết định lọc.
- **Có thể thử riêng sau khi xem learning curve và tail error:** Huber loss với `beta` theo đơn vị target đang scale, hoặc gradient clipping 1.0 nếu loss/gradient thực sự mất ổn định. Hiện mã LSTM dùng MSE, chưa hỗ trợ hai cấu hình này; không thêm key YAML mà kỳ vọng chúng hoạt động.
- **Chưa khuyến nghị bật sample weighting 2.5–3.0 cho active phase:** mục tiêu hiện tại ưu tiên dự báo natural drying không có tưới tương lai, còn mask `irrigated` chỉ là lát đánh giá và bao gồm cửa sổ có ảnh hưởng tưới. Tăng trọng số lát này có thể đổi mục tiêu tối ưu; chỉ thử khi yêu cầu sản phẩm ưu tiên rõ pha đó và so sánh riêng theo lát trên Validation.
- **Chưa cần scheduler mặc định:** learning curve hiện có hội tụ tốt và best epoch là 43; dao động validation nhẹ sau đó được xử lý bằng early stopping/patience. Nếu các lần chạy mới cho thấy plateau không ổn định, scheduler cần được thêm và đánh giá như một thay đổi độc lập.
- **Chưa thấy bằng chứng cần thay lọc hiện tại bằng median filter hoặc lọc mưa:** không có cờ mưa trong schema giả lập/telemetry, và lọc kiểu này có thể xóa tín hiệu vật lý thật.

## 6. Tham số bộ sinh dữ liệu giả lập

Các giá trị nằm trong [`configs/simulation.yaml`](./configs/simulation.yaml). Chỉnh chúng làm thay đổi dữ liệu sinh ra, không trực tiếp chỉnh thuật toán tối ưu của mô hình.

| Nhóm / tham số | Tác dụng tới dữ liệu |
|---|---|
| `seed` | Tái lập chuỗi giả lập. Đổi seed để thử chuỗi khác; không làm mô hình có năng lực hơn. |
| `days` | Số ngày dữ liệu. Tăng số ngày thường tăng số cửa sổ huấn luyện, nhưng không thay thế dữ liệu thực nghiệm đa dạng. |
| `soil.noise_sd` | Nhiễu đo SM. Tăng làm dữ liệu khó hơn và tín hiệu kém sạch hơn. |
| `soil.k0_per_hour`, `alpha`, `beta` | Tốc độ khô nền và mức ảnh hưởng của nhiệt độ/ánh sáng lên động học đất. |
| `soil.gain_per_ml`, `infiltration_steps` | Mức tăng SM theo lượng nước và thời gian nước thấm dần. |
| `controller.pulse_ml`, `pulse_ml_sd` | Lượng nước mỗi xung và độ dao động giữa các lần tưới. |
| `controller.random_irrigation_prob` | Tần suất tưới ngẫu nhiên ngoài luật ngưỡng; thay đổi số và phân bố sự kiện tưới. |
| `controller.water_unknown_prob` | Tần suất mô phỏng lượng nước không xác định; cao hơn có thể làm giảm số cửa sổ hợp lệ quanh lần tưới. |
| `faults.missing_*_rate`, `outlier_rate`, `duplicate_rate`, `flatline_events`, `step_events`, `env_fault_rate` | Tạo lỗi/thiếu dữ liệu để kiểm tra độ bền của tiền xử lý. Tăng các lỗi này thường làm giảm dữ liệu hợp lệ; không nên giảm chỉ để có metric đẹp. |

Kết quả trên dữ liệu giả lập chỉ xác nhận pipeline hoạt động với những giả định đã đặt. Không dùng việc tăng số ngày hoặc làm dữ liệu dễ hơn để tuyên bố hiệu năng trên hệ thống thật.

## 7. Cách chạy tìm tham số trên Validation (WSL)

Từ WSL terminal, vào thư mục `ml/`, kích hoạt môi trường python3 rồi chạy HPO:

```bash
cd /mnt/e/dgh6305/hcmut/hcmut-ce/ce-project/ml_src/ml
source .venv/bin/activate

# Tìm cấu hình RF từ hpo_grid trong configs/rf.yaml
python3 scripts/train.py \
  --dataset ../data/processed/ds-sim-v0.1 \
  --model rf \
  --hpo

# Tìm cấu hình LSTM từ hpo_grid trong configs/lstm.yaml,
# sau đó huấn luyện seed và chọn seed tốt nhất theo Validation
python3 scripts/train.py \
  --dataset ../data/processed/ds-sim-v0.1 \
  --model lstm \
  --hpo \
  --seeds 5

# So sánh các run trên Validation
python3 scripts/evaluate.py \
  --dataset ../data/processed/ds-sim-v0.1 \
  --runs artifacts/runs/* \
  --split val
```

Để thử thủ công, sửa giá trị trong `configs/lstm.yaml` hoặc `configs/rf.yaml` rồi huấn luyện lại. Mỗi run lưu cấu hình/siêu tham số và kết quả Validation trong `artifacts/runs/<model>-<dataset>-<timestamp>/`. Nếu thư mục có run cũ từ dataset khác, chỉ truyền các thư mục run phù hợp vào `--runs`.

## 8. Nguyên tắc chọn cấu hình

1. Giữ nguyên Test trong lúc thử tham số. Dùng Validation để so sánh MAE/RMSE, đồng thời xem `natural_drying` và các lát cắt quan trọng, không chỉ nhìn một metric tổng.
2. Nếu Train tốt hơn rõ rệt nhưng Validation kém/không cải thiện, nghi ngờ overfit: giảm `hidden_size`/`num_layers` hoặc RF `max_depth`, tăng `min_samples_leaf`/dropout, hay thu thập thêm dữ liệu đa dạng.
3. Nếu cả Train và Validation đều kém, kiểm tra trước schema, đơn vị, chất lượng nhãn, độ phủ của các điều kiện dữ liệu và đặc trưng; chỉ sau đó mới thử tăng năng lực mô hình hoặc điều chỉnh learning rate.
4. Thử một nhóm tham số tại một thời điểm, ghi lại dataset version, config, seed và Validation metrics để có thể tái lập.
5. Chỉ đánh giá `test` một lần sau khi đã đóng băng cấu hình. Các metric của dữ liệu giả lập không đại diện cho kết quả thực nghiệm.

Hiện cấu hình không khai báo `weight_decay`, learning-rate scheduler, gradient clipping hay trọng số loss theo mẫu. Không nên ghi vào YAML và kỳ vọng chúng có tác dụng nếu mã huấn luyện chưa hỗ trợ các tham số đó.
