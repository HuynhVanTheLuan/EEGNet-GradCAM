# Giao thức nghiên cứu

## Dữ liệu và chia tập

Dùng CHB-MIT để phát triển và Siena để đánh giá ngoài trên bệnh nhân chưa dùng khi phát triển. Tập con CHB-MIT gồm sáu nhóm bệnh nhân, gộp các bản ghi thuộc cùng người vào P01. Giữ manifest tại `configs/splits/outer_inner_folds.json`. Chia theo bệnh nhân trước khi tạo cửa sổ.

| Fold | Train | Validation | Test |
|---|---|---|---|
| 1 | P02, P03, P06 | P05 | P01, P04 |
| 2 | P01, P03, P04 | P06 | P02, P05 |
| 3 | P01, P04, P05 | P02 | P03, P06 |

Mỗi nhóm xuất hiện ở test một lần. Chỉ dùng validation để chọn checkpoint và ngưỡng. Khóa lựa chọn của cả ba fold trước khi xem kết quả test.

## Tiền xử lý

- Dùng 18 kênh bipolar theo thứ tự trong cấu hình và 256 Hz. Kiểm tra kênh, tần số, thời lượng, nhãn và khả năng đọc EDF. Ghi lý do loại bản ghi.
- Lọc bandpass 0,5–40 Hz bằng MNE. Không thêm notch riêng.
- Cửa sổ 4 giây, stride 0,5 giây cho train, validation và test. Nhãn dương khi ít nhất 50% cửa sổ giao với khoảng cơn đã chú thích. Xử lý từng EDF riêng.
- So sánh có ICA và không ICA. Fit Extended Infomax riêng trên dữ liệu train của mỗi fold, seed 42, dùng bản sao high-pass 1 Hz để fit. Chỉ loại thành phần nhiễu mắt hoặc cơ rõ ràng qua rà soát train và ghi lý do. Giữ thành phần chưa chắc chắn.
- Chuẩn hóa Z-score theo kênh bằng thống kê train của từng fold. Áp dụng thống kê đó cho validation và test.

## Huấn luyện và đánh giá

Giữ kiến trúc EEGNet. Dùng Weighted Cross-Entropy với trọng số tính từ nhãn cửa sổ train. Cấu hình nhẹ ban đầu dùng learning rate 0,001, weight decay 0, batch 64, tối đa 12 epoch và dừng sớm sau 3 epoch không cải thiện average precision trên validation. Seed 42. Dùng Logistic Regression trên đặc trưng công suất các dải tần làm baseline, C = 1 và class_weight = balanced.

Chọn ngưỡng trên validation với sensitivity ít nhất 0,80 nếu đạt được. Báo cáo accuracy, sensitivity, specificity và F1 theo bệnh nhân, tổng hợp trung bình và độ lệch chuẩn. Ghi số mẫu, ngưỡng, checkpoint và cấu hình. Các mục tiêu nghiên cứu cần được kiểm chứng bằng kết quả thực nghiệm.

Sau khi khóa mô hình, đánh giá Siena một lần với các kênh tương thích và thống kê chuẩn hóa từ CHB-MIT. Ghi các bản ghi không tương thích. Không tinh chỉnh trên Siena. Tạo Grad-CAM tại lớp convolution cuối trên các cửa sổ cơn và nền được chọn trước. Rà soát định tính theo đặc điểm EEG và ghi giới hạn độ phân giải theo kênh. Kết quả phục vụ nghiên cứu.

## Chạy tiền xử lý CHB-MIT

```bash
python scripts/preprocess_chbmit_no_ica.py --data-root /path/to/chbmit --limit-recordings 1
python scripts/preprocess_chbmit_no_ica.py --data-root /path/to/chbmit
python scripts/preprocess_chbmit_ica.py --stage fit --fold fold_1
# Điền bảng đoạn nền sạch cục bộ khi chương trình yêu cầu, rồi chạy lại.
# Rà soát các thành phần ICA trên train trước khi áp dụng.
python scripts/preprocess_chbmit_ica.py --stage apply --fold fold_1 --review-confirmed --verify-only
```

Lặp lại cho từng fold. Đối chiếu đoạn nền 300–600 giây với nhãn cơn trước khi fit. Bảng đoạn fit có các cột group_id, source_edf, start_seconds, duration_seconds. Bảng rà soát có fold_id, component_index, artifact_class và reason. Nếu không có thành phần rõ ràng, giữ tất cả và ghi nhận quyết định. Dữ liệu, bảng đường dẫn và mô hình chỉ lưu cục bộ trong data/.

Với `--verify-only`, chương trình áp dụng ICA và kiểm tra tín hiệu từng bản ghi, lưu bảng kiểm tra mà không lưu thêm bản FIF. Khi huấn luyện, đọc FIF không ICA rồi dùng `apply_fold_ica` với mô hình và danh sách loại của đúng fold. Bỏ `--verify-only` nếu có đủ dung lượng để lưu toàn bộ nhánh ICA.

## Kiểm tra chia tập

Chạy trước khi tạo cửa sổ. Hai manifest CSV và JSON phải thống nhất, các vai trò trong mỗi fold phải độc lập theo nhóm bệnh nhân, và mỗi nhóm chỉ xuất hiện một lần ở outer-test.

```bash
python scripts/validate_patient_splits.py
python scripts/validate_patient_splits.py --inventory outputs/chbmit_quality/kiem_ke_ban_ghi.csv
```

Tùy chọn thứ hai kiểm tra thêm ánh xạ bản ghi CHB-MIT về nhóm bệnh nhân và phát hiện bản ghi trùng. Giữ bảng kiểm kê cục bộ.

## Cửa sổ và DataLoader

Đọc FIF đã lọc từ manifest và nối với bảng kiểm kê, nhãn theo nhóm bệnh nhân và bản ghi. Chỉ dùng bản ghi hợp lệ. Mỗi EDF có lưới bắt đầu tại mẫu 0, bước 128 mẫu, chiều dài 1024 mẫu. Bỏ phần đuôi không đủ cửa sổ và không nối qua ranh giới EDF. Nhãn 1 khi hợp các khoảng cơn nửa mở giao ít nhất 512 mẫu với cửa sổ. Mọi tập dùng cùng quy tắc.

Thống kê Z-score là trung bình và độ lệch chuẩn tổng thể theo kênh trên từng mẫu tín hiệu duy nhất của các bản ghi train trong fold, kể cả phần đuôi. Tính theo khối để giới hạn bộ nhớ. Validation và outer-test dùng thống kê train tương ứng. Nhánh ICA áp dụng mô hình và danh sách loại đã rà soát của fold lên từng đoạn đọc trước khi chuẩn hóa. Không fit lại ICA trên cửa sổ.

```bash
python scripts/prepare_window_loaders.py --index-only
python scripts/prepare_window_loaders.py --variant no_ica --check-batch
# Chỉ chạy sau khi đã rà soát thành phần ICA của từng fold.
python scripts/prepare_window_loaders.py --variant ica --review-confirmed --check-batch
```

Có thể dùng `--fold fold_1` để giới hạn một fold. Lệnh tính thống kê đọc toàn bộ tín hiệu train nên có thể mất thời gian. Kết quả JSON lưu cục bộ trong `data/processed/window_statistics/`. Chế độ chỉ lập chỉ mục đếm cửa sổ từ metadata, chưa kiểm tra mẫu tín hiệu.

Ví dụ sử dụng trong mã huấn luyện, chạy từ thư mục gốc repo

```python
import json
from pathlib import Path
from src.preprocessing.window_pipeline import (
    load_project, project_records, make_loaders,
)
from src.utils.reproducibility import set_seed

config, splits = load_project(Path("."))
set_seed(config["seed"], config["deterministic"])
records = project_records(
    "data/processed/chbmit_preprocessing",
    "outputs/chbmit_quality/kiem_ke_ban_ghi.csv",
    "outputs/chbmit_quality/nhan_cac_con.csv",
)
fold = splits["fold_design"]["folds"][0]
stats = json.loads(Path("data/processed/window_statistics/fold_1_no_ica.json").read_text())
loaders = make_loaders(records, fold, config, stats, batch_size=64)
x, y = next(iter(loaders["train"]))  # [batch, 18, 1024], [batch]
# EEGNet của TorchEEG nhận x.unsqueeze(1).
```

Với nhánh ICA, gọi `fold_ica` từ `src.preprocessing.window_pipeline` với thư mục processed, bảng rà soát và fold. Truyền mô hình và chữ ký trả về qua `ica` và `signature`, cùng `variant="ica"`, vào `make_loaders`. Loader đọc FIF theo nhu cầu, giữ thứ tự validation/test và xáo trộn train bằng seed cấu hình. Không dùng outer-test để chọn mô hình hay ngưỡng.
