"""irrigation_ml – dự báo độ ẩm đất SM tại t+30 phút cho hệ thống tưới IoT.

Gói này dựng dataset, huấn luyện, đánh giá và đóng gói mô hình; cung cấp
`serving.Predictor` dùng CHUNG tiền xử lý với lúc huấn luyện. Gói không tự phát
lệnh tưới: server gọi Predictor, rồi đi qua decision -> safety_gate -> lệnh.
"""
__version__ = "0.1.0"
