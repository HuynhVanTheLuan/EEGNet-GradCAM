# Giao thức đánh giá EEGNet

## Dữ liệu và outer-test
Dùng sáu nhóm CHB-MIT: P01 = chb01+chb21, P02 = chb03, P03 = chb05, P04 = chb08, P05 = chb14, P06 = chb23. Chia theo bệnh nhân trước khi tạo cửa sổ; mỗi EDF xử lý riêng. Manifest cố định tại `configs/splits/outer_inner_folds.json`.

| Fold | Train | Validation | Outer-test |
|---|---|---|---|
| 1 | P02, P03, P06 | P05 | P01, P04 |
| 2 | P01, P03, P04 | P06 | P02, P05 |
| 3 | P01, P04, P05 | P02 | P03, P06 |

Mỗi nhóm làm outer-test đúng một lần. Chỉ validation được dùng chọn mô hình, checkpoint và ngưỡng. Nhóm validation là P05, P06, P02; P01, P03, P04 không làm validation. Ghi nhận đây là giới hạn của manifest; P01 cũng chiếm phần lớn thời lượng train ở fold 2–3. Chốt cả ba fold trước khi xem outer-test; không điều chỉnh theo test.

## Tiền xử lý, quy tắc loại file và chọn tham số
Dùng 256 Hz, bandpass 0.5–40 Hz, cửa sổ 4 giây và thứ tự 18 kênh trong `configs/base.yaml`. Nhãn dương khi cửa sổ `[start,end)` chồng lấp khoảng cơn ít nhất 50%; không loại đoạn quanh cơn. Stride train nền/cơn 4.0/0.5 giây; validation/test 0.5 giây, giữ phân bố tự nhiên.

Quy tắc loại file EDF khi kiểm kê từ summary và header MNE (`src/preprocessing/chbmit_summary.py`):
1. `missing_standard_channel`: loại nếu thiếu bất kỳ kênh nào trong 18 kênh chuẩn (`configs/base.yaml -> data.channel_order`).
2. `invalid_sampling_rate`: loại nếu tần số lấy mẫu khác `256 Hz`.
3. `duration_lt_window`: loại nếu thời lượng bản ghi nhỏ hơn 4.0 giây (1024 mẫu) hoặc không hợp lệ.
4. `invalid_seizure_interval`: loại bản ghi/sự kiện nếu `end_sec <= start_sec`, `start_sec < 0`, vượt quá thời lượng bản ghi hoặc số cơn khai báo không khớp.
5. `unreadable_edf`: loại nếu MNE không đọc được file EDF hoặc header EDF thực tế vi phạm các điều kiện 1–3.
Các kênh giả `-` (`chb14`, `chb21`) và kênh lặp `T8-P8` (lấy bản ghi đầu theo `channel_order`) không bị loại nếu đủ 18 kênh chuẩn.

So sánh ICA và không ICA với cùng EEGNet và các bước khác giữ nguyên. ICA fit riêng mỗi fold trên train: MNE Extended Infomax, `n_components=0.99`, seed 42, dùng bản sao high-pass 1 Hz để fit; áp dụng phép biến đổi train-fit lên train/validation/outer-test. Rà soát thành phần trên train, không xem nhãn cơn; dựa vào chuỗi hoạt hóa, phổ và trọng số kênh. Chỉ loại thành phần rõ ràng có xung chậm ưu thế ở kênh trán (mắt) hoặc hoạt động broadband không đều ưu thế ở kênh ngoại vi (cơ); giữ thành phần mơ hồ và lưu mã/lý do. Z-score từng kênh sau tiền xử lý, fit thống kê trên train rồi áp dụng cho validation/test. Tính trọng số loss từ tần suất nhãn cửa sổ train sau stride của từng fold.

EEGNet: learning rate {0.001, 0.0003}, weight decay {0, 0.0001}, batch 128, tối đa 12 epoch, patience 3 theo average precision (AP) validation. Batch/epoch/patience là giới hạn chạy thực nghiệm đã chốt trong timeline, không phải thông số được quy định trong đề cương. Logistic Regression: C {0.1, 1, 10}, `class_weight=balanced`, `max_iter=1000`. Seed 42. Chọn average precision (AP) validation cao nhất; hòa trong 0.0001 thì ưu tiên không ICA, Logistic Regression, regularization mạnh hơn, rồi thứ tự cấu hình. Ngưỡng mỗi fold: ngưỡng cao nhất đạt seizure sensitivity ≥0.80; nếu không đạt, sensitivity cao nhất, hòa thì specificity rồi ngưỡng cao hơn.

## Báo cáo và Grad-CAM
Báo cáo accuracy, sensitivity, specificity, F1, PR-AUC (định nghĩa bằng average precision), MCC theo bệnh nhân; tổng hợp macro mean ± độ lệch chuẩn. Sau khi khóa model, threshold và test metrics, chạy Grad-CAM tại `temporal_conv` và `final_conv`. Chọn trước mỗi bệnh nhân outer-test: cửa sổ 4 giây từ onset cơn đầu tiên và 4 giây đầu EDF nền đầu tiên; ghi recording ordinal 1-based sau khi sắp xếp EDF theo relative path trong nhóm để nhận diện file; vẽ bất kể dự đoán, thiếu thì ghi thiếu. Không dùng heatmap chọn model. Siena chỉ suy luận một lần sau khi khóa model, không tinh chỉnh trên Siena. Mục tiêu nghiên cứu là giả thuyết hoặc kỳ vọng, không phải kết quả; chỉ báo cáo kết quả sau khi có thực nghiệm và kiểm chứng.
