# Từ điển dữ liệu mẫu

Tài liệu này mô tả các trường được đọc từ:

- `dataset_drip_ok.csv`
- `irrigation_continuous_corrected_v6.xlsx`

Kiểu dữ liệu trong bảng là kiểu nên dùng sau khi phân tích đúng định dạng, không chỉ là kiểu mà trình đọc mặc định tự suy ra. Số lượng bản ghi và giá trị thiếu được kiểm tra trực tiếp trên các tệp hiện có.

## 1. `dataset_drip_ok.csv`

Tệp có **3.780 bản ghi**, 6 trường. Dấu phân cách cột là dấu chấm phẩy (`;`), dấu thập phân là dấu phẩy (`,`). Mỗi cột có 78 giá trị trống (2,1%).

| Trường | Kiểu đọc thô | Kiểu dữ liệu nên dùng | Ví dụ / giá trị quan sát | Giải thích |
|---|---|---|---|---|
| `Soil` | Văn bản | Số thực (`float`) | `22,0`; `24,0` | Giá trị cảm biến đất. Dữ liệu không cung cấp đơn vị hay quy ước hiệu chuẩn cụ thể. |
| `Temp` | Văn bản | Số thực (`float`) | `29,7`; `29,6` | Nhiệt độ; đơn vị không được ghi trong tệp. |
| `Humi` | Văn bản | Số thực (`float`) | `77,6`; `78,4` | Độ ẩm; tệp không ghi rõ đơn vị, dù các giá trị trông giống phần trăm. |
| `Light Intensity` | Số nguyên | Số nguyên (`int`) | `1418`; `1370` | Giá trị cường độ ánh sáng; không có đơn vị hoặc thang đo được khai báo. |
| `fieldworks` | Số nguyên | Mã phân loại (`int`/category) | `1`–`6` | Trường mã có 6 giá trị khác nhau. Không có mô tả ánh xạ mã sang ý nghĩa trong tệp. |
| `Pump` | Số nguyên | Mã phân loại (`int`/category) | `0`, `1`, `2` | Trạng thái/mã liên quan đến bơm. Vì có giá trị `2`, không nên mặc định coi đây là cờ nhị phân bật/tắt; ý nghĩa từng mã không được giải thích trong tệp. |

### Cách đọc CSV

Nếu dùng pandas, hãy chỉ rõ dấu phân cách và dấu thập phân để tránh đọc toàn bộ mỗi dòng thành một cột hoặc giữ số thập phân dưới dạng văn bản:

```python
import pandas as pd

df = pd.read_csv("dataset_drip_ok.csv", sep=";", decimal=",")
```

Trong nội dung CSV, `Soil`, `Temp` và `Humi` hiện là chuỗi như `22,0`; sau khi đọc với `decimal=","`, chúng có thể được chuyển thành số thực. Tệp không có trường thời gian nên không thể xác định thứ tự theo thời gian chỉ từ các cột hiện có.

## 2. `irrigation_continuous_corrected_v6.xlsx`

Workbook có hai sheet:

- **`Data`**: 139.680 bản ghi, một bản ghi mỗi phút.
- **`Notes`**: mô tả nguồn gốc dữ liệu, nhãn, cách tạo dữ liệu và các vấn đề chất lượng.

Các ô dữ liệu của `Data` được lưu dưới dạng số trong Excel; cột `Timestamp` được định dạng ngày/giờ. Bảng dưới đây nêu kiểu phân tích phù hợp.

| Trường | Kiểu Excel quan sát | Kiểu dữ liệu nên dùng | Giá trị thiếu | Giải thích |
|---|---|---|---:|---|
| `Timestamp` | Số Excel định dạng ngày/giờ | Ngày giờ (`datetime`) | 0 | Thời điểm ghi nhận; mỗi hàng tương ứng một phút. Nên chuyển sang datetime khi phân tích. |
| `Soil Moisture 1` | Số | Số thực (`float`) | 2.514 (1,8%) | Độ ẩm đất cảm biến 1. Theo `Notes`, giá trị này được mô phỏng; không có đơn vị vật lý nêu trong workbook. |
| `Soil Moisture 2` | Số | Số thực (`float`) | 2.514 (1,8%) | Độ ẩm đất cảm biến 2; được mô phỏng, không có đơn vị vật lý nêu trong workbook. |
| `Soil Temp1` | Số | Số thực (`float`) | 2.514 (1,8%) | Nhiệt độ đất cảm biến 1, đơn vị °C theo ghi chú. Có giá trị lỗi/outlier được cố ý đưa vào, gồm `-127` và `85`. |
| `Soil Temp2` | Số | Số thực (`float`) | 2.514 (1,8%) | Nhiệt độ đất cảm biến 2, đơn vị °C theo ghi chú; cũng có thể chứa lỗi/outlier. |
| `Env Temp` | Số | Số thực (`float`) | 2.514 (1,8%) | Nhiệt độ môi trường/không khí, °C. Ghi chú nêu có nhiễu và một số số đo lỗi. |
| `Humidity` | Số | Số thực hoặc số nguyên (`float`/`int`) | 2.514 (1,8%) | Độ ẩm môi trường, biểu diễn theo phần trăm trong ghi chú; có nhiễu và số đo lỗi. |
| `LDR` | Số | Số thực hoặc số nguyên (`float`/`int`) | 2.514 (1,8%) | Giá trị cảm biến ánh sáng LDR; ghi chú mô tả nhiễu/outlier nhưng không quy định đơn vị đo. |
| `Keladi` | Số | Nhãn phân loại nhị phân (`int`/category) | 698 (0,5%) | Nhãn tưới Keladi theo từng phút: `1` = sự kiện tưới đang diễn ra, `0` = không tưới. Ghi chú cảnh báo có lỗi nhãn được cố ý chèn. |
| `Jasmine` | Số | Nhãn phân loại nhị phân (`int`/category) | 698 (0,5%) | Nhãn tưới Jasmine theo từng phút: `1` = sự kiện tưới đang diễn ra, `0` = không tưới. Ghi chú cảnh báo có lỗi nhãn được cố ý chèn. |
| `Best Time` | Số | Nhãn phân loại nhị phân (`int`/category) | 0 | Nhãn thời điểm: `1` = thời điểm tốt hoặc được phép tưới; `0` = khung 10:00–15:59, khi tưới bị dừng theo ghi chú. |

## 3. So sánh và lưu ý sử dụng

- CSV có các số thập phân dùng dấu phẩy và cần được đọc đúng cấu hình; workbook đã lưu các giá trị số dưới dạng số Excel.
- CSV có các trường `fieldworks` và `Pump` nhưng không giải thích bảng mã. Không nên suy diễn `Pump` là nhãn bật/tắt nhị phân.
- Workbook có chuỗi thời gian một phút và các nhãn tưới riêng cho Keladi/Jasmine; đây là dữ liệu **bán tổng hợp** theo ghi chú trong sheet `Notes`. Độ ẩm đất và nhãn tưới được mô phỏng; nhiễu, giá trị thiếu, outlier và lỗi nhãn cũng được thêm có chủ ý.
- Không nên xem các giá trị thiếu là số 0. Cần xử lý ô trống trước khi huấn luyện hoặc tính thống kê.
- Cần kiểm tra và xử lý outlier/nhãn sai trong workbook theo mục đích sử dụng; kiểu dữ liệu số hợp lệ không đảm bảo rằng giá trị cảm biến là hợp lệ.
- Hai tệp không có cùng schema và không nên ghép theo cột chỉ dựa trên tên gần giống. Chẳng hạn, `Soil` của CSV không được workbook xác nhận là tương đương với `Soil Moisture 1` hoặc `Soil Moisture 2`.

## 4. Đối chiếu với pipeline huấn luyện trong `ml/`

Pipeline không đưa nguyên các cột thô vào mô hình. Nó chuẩn hóa dữ liệu theo schema trong [`schema.py`](./ml/src/irrigation_ml/schema.py), dựng lưới 5 phút và tạo đặc trưng theo [`features.yaml`](./ml/configs/features.yaml). Mô hình dùng 6 bước lịch sử (30 phút) để hồi quy `sm_pct` tại `t+6` (30 phút sau), không phân loại bơm.

| Thành phần pipeline | Trường/đặc trưng dùng | Tương ứng trong workbook `.xlsx` | Tương ứng trong CSV mẫu | Kết luận |
|---|---|---|---|---|
| Thời gian và chia chuỗi | `timestamp` | `Timestamp` | Không có | Workbook có trường thời gian, nhưng cần chuyển Excel serial sang thời gian hoặc epoch giây theo cấu hình. CSV không có thời gian nên chưa tạo được cửa sổ chuỗi. |
| Phân vùng dữ liệu | `zone_id` | Không có cột riêng; cấu hình public tách `Soil Moisture 1`/`Keladi` thành `zone_1` và `Soil Moisture 2`/`Jasmine` thành `zone_2` | Không có ánh xạ được khai báo; `fieldworks` chưa được giải nghĩa | Workbook có thể tạo hai vùng bằng cấu hình; CSV không thể xác định vùng từ thông tin hiện có. |
| Độ ẩm đất đầu vào và nhãn | `sm_pct` | `Soil Moisture 1` hoặc `Soil Moisture 2`, tùy vùng | `Soil` có thể là ứng viên theo tên/giá trị, nhưng đơn vị và hiệu chuẩn chưa được xác nhận | Workbook được ánh xạ rõ trong cấu hình public. `Soil` chưa đủ căn cứ để khẳng định tương đương. |
| Nhiệt độ môi trường | `temp_c` | `Env Temp` | `Temp` có thể là ứng viên, nhưng CSV không khai báo đơn vị | Workbook được ánh xạ rõ; CSV cần xác nhận đơn vị. |
| Độ ẩm môi trường | `rh_pct` | `Humidity` | `Humi` có thể là ứng viên; đơn vị chưa được xác nhận trong CSV | Workbook được ánh xạ rõ; CSV cần xác nhận đơn vị/thang đo. |
| Ánh sáng | `light_pct` với dữ liệu public; `lux` cho hệ thống thật | `LDR` → `light_pct`, không phải `lux` | `Light Intensity` không thể so khớp an toàn: thang giá trị quan sát tới hàng nghìn, trong khi public `light_pct` là 0–100; cũng chưa xác định được đó là lux | Workbook được ánh xạ rõ. CSV cần xác định đơn vị và hiệu chuẩn trước khi dùng. |
| Tưới đã xảy ra | `irrigation_ml` và đặc trưng lịch sử tưới | `Keladi`/`Jasmine` được dùng để dựng sự kiện tưới; lượng nước quy đổi từ phút bơm × 100 mL/phút theo **giả định** cấu hình | `Pump` có các mã `0`, `1`, `2`; loader public chỉ đếm mã `1` là phút bơm và CSV không có mô tả mã hoặc thời gian | Workbook có đường ánh xạ trong cấu hình public. `Pump` CSV chưa thể dùng nếu chưa xác nhận ý nghĩa mã và quy đổi lượng nước. Các nhãn bơm không phải đầu ra của mô hình. |
| Đặc trưng thời gian và động học | `hour_sin`, `hour_cos`, `delta_sm` | Được tính từ `Timestamp` và `sm_pct` | Không thể tính đáng tin cậy nếu thiếu timestamp/chuỗi thời gian | Được pipeline suy ra, không phải cột đầu vào thô. |
| Lịch sử tưới gần nhất | `minutes_since_irrigation` (thêm cho RF) | Tính từ các sự kiện tưới đã dựng | Chưa tính được đáng tin cậy từ `Pump` hiện có | Đặc trưng dẫn xuất; RF dùng thêm trường này so với LSTM. |
| Đặc trưng đầu vào LSTM | `sm_pct`, `temp_c`, `rh_pct`, ánh sáng, `irrigation_ml`, `hour_sin`, `hour_cos`, `delta_sm` | Có thể tạo sau ánh xạ và tiền xử lý nêu trên | Thiếu thời gian, vùng và ánh sáng có đơn vị phù hợp; chưa thể tạo trọn bộ | 8 đặc trưng mỗi bước, theo `features.yaml`. |
| Đặc trưng đầu vào RF | 8 trường LSTM ở trên + `minutes_since_irrigation` | Có thể tạo nếu dựng được lịch sử sự kiện tưới | Chưa đủ dữ liệu/mapping | RF dùng thêm một đặc trưng, rồi flatten cửa sổ 6 bước theo cấu hình. |
| Nhãn huấn luyện | `sm_pct` đo được tại `t+6` | Độ ẩm đất cảm biến theo từng vùng | `Soil` chỉ là ứng viên; thiếu timestamp nên chưa xác định được `t+6` | `Keladi`, `Jasmine`, `Best Time` **không** phải nhãn dự đoán của mô hình. |

### Các trường trong hai tệp không được pipeline dùng trực tiếp

- Workbook: `Soil Temp1`, `Soil Temp2` và `Best Time` không nằm trong schema đặc trưng hiện tại. `Keladi`/`Jasmine` chỉ giúp dựng lịch sử tưới và mặt nạ đánh giá; không phải đầu vào hoặc mục tiêu phân loại bơm.
- CSV: `fieldworks` chưa có mapping trong schema/config. `Pump` chưa được dùng trực tiếp, vì ý nghĩa các mã chưa rõ. Không có trường nào trong CSV khớp tên trực tiếp với schema `ml/`.
- Metadata như `sensor_flag`, `calibration_version`, `rule_version`, `run_phase` là một phần schema đầu vào tổng quát/chất lượng; chúng không nằm trong danh sách đặc trưng mô hình hiện tại.

### Khả năng đưa hai tệp vào quy trình hiện tại

- **Workbook**: các trường cảm biến và nhãn có mapping public tương ứng trong [`public_mendeley.yaml`](./ml/configs/public_mendeley.yaml), nhưng loader public hiện dùng `pandas.read_csv`, không đọc trực tiếp `.xlsx`. Ngoài ra, cấu hình mong `Timestamp` dạng epoch giây (`timestamp_unit: s`), trong khi workbook lưu ngày giờ dưới dạng Excel serial. Cần chuyển sheet `Data` sang CSV và chuyển `Timestamp` sang epoch giây, hoặc chỉnh cấu hình/loader để parse đúng Excel datetime, trước khi chạy pipeline public.
- **CSV mẫu**: chưa thể dùng trực tiếp để train pipeline chuỗi thời gian. Cần có timestamp và vùng, xác nhận mapping/đơn vị các cảm biến, đồng thời làm rõ mã `Pump` và `fieldworks`. Không nên tự gán các mã này chỉ dựa vào tên cột.
- Cấu hình dữ liệu public là một lựa chọn kiểm chứng pipeline; đường chạy mặc định trong project dùng nguồn `export_csv`. Xem [`data.yaml`](./ml/configs/data.yaml), [`load_public.py`](./ml/src/irrigation_ml/io/load_public.py) và [`README.md`](./ml/README.md).
