# Giao thức nghiên cứu

## Phạm vi thực nghiệm

Dùng tập con 6 bệnh nhân CHB-MIT, dự kiến tổng dung lượng khoảng 10–11 GB. Gộp `chb01` và `chb21` thành cùng một nhóm độc lập khi chia dữ liệu. Đánh giá bằng GroupKFold 3-fold, nhóm theo bệnh nhân.

So sánh hai nhánh tiền xử lý có ICA và không ICA bằng cùng mô hình EEGNet với Weighted Cross-Entropy. Dùng một baseline Logistic Regression. Không thêm Shallow CNN vào phương án hiện tại.

## Tiền xử lý và cửa sổ

Cấu hình hiện tại dùng 256 Hz, lọc 0.5–40 Hz, cửa sổ 4 giây và 18 kênh. Khi train, stride đoạn nền là 4.0 giây và stride đoạn có cơn là 0.5 giây. Validation/test dùng stride 0.5 giây.

Chuẩn hóa phải được fit từ dữ liệu train của fold tương ứng. Không để bệnh nhân hoặc bản ghi liên quan rò rỉ giữa các phần train/validation/test. Chốt rõ cách tạo validation bên trong từng fold trước khi triển khai split; mọi lựa chọn mô hình/ngưỡng chỉ dùng dữ liệu huấn luyện/validation.

## Grad-CAM

Tạo Grad-CAM ở temporal convolution và đối chiếu với lớp convolution cuối. Chốt mô hình/thiết lập trước khi chọn ca để phân tích định tính; ghi rõ cách chọn ca và không dùng hình test để điều chỉnh mô hình.

## Siena và báo cáo

Sau khi đóng băng mô hình, chạy suy luận Siena đúng một lần. Không tinh chỉnh mô hình, ngưỡng hoặc tiền xử lý trên Siena. Báo cáo định lượng theo từng bệnh nhân và tổng hợp phù hợp; thực hiện phân tích định tính Grad-CAM sau khi đã chốt lựa chọn mô hình.

Báo cáo accuracy, sensitivity, specificity, F1, PR-AUC và MCC; nêu số bệnh nhân/mẫu, cách tổng hợp metric, cấu hình và phiên bản môi trường. Chỉ ghi kết quả thực nghiệm đã chạy và kiểm tra.

## Bảo vệ dữ liệu

Chỉ sử dụng dữ liệu được phép truy cập. Không đưa EEG gốc, thông tin định danh bệnh nhân, checkpoint hoặc thông tin nhạy cảm lên Git. Dùng mã giả danh trong split và báo cáo. Kết quả mô hình/Grad-CAM là đầu ra nghiên cứu, không phải chẩn đoán lâm sàng.
