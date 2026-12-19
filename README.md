# Phát hiện cơn động kinh từ EEG bằng EEGNet và Grad-CAM

Dự án nghiên cứu phân loại cửa sổ EEG có cơn và không có cơn. CHB-MIT dùng để phát triển, Siena dùng để đánh giá ngoài.

## Phương án

- Sáu nhóm bệnh nhân CHB-MIT, chia ba fold theo bệnh nhân.
- Lọc 0,5–40 Hz, 18 kênh bipolar, 256 Hz. Cửa sổ 4 giây, stride 0,5 giây.
- So sánh EEGNet với Weighted Cross-Entropy trên hai nhánh có ICA và không ICA.
- Baseline Logistic Regression trên công suất các dải tần.
- Đánh giá accuracy, sensitivity, specificity và F1 theo bệnh nhân.
- Grad-CAM tại lớp convolution cuối. Đánh giá Siena sau khi khóa mô hình.

Xem [giao thức nghiên cứu](docs/protocol.md) để biết quy trình và giới hạn.

## Môi trường

```bash
conda env create -f environment.yml
conda activate eegnet-gradcam
python -m pip check
python -m unittest discover -s tests -v
```

## Tiền xử lý

Tải dữ liệu được phép sử dụng từ PhysioNet theo điều kiện của từng bộ dữ liệu. Thay đường dẫn bên dưới bằng thư mục chứa các thư mục CHB-MIT.

```bash
python scripts/prepare_chbmit_labels.py --data-root /path/to/chbmit
python scripts/preprocess_chbmit_no_ica.py --data-root /path/to/chbmit --limit-recordings 1
```

Hướng dẫn chạy toàn bộ dữ liệu và ICA nằm trong [giao thức](docs/protocol.md). Pipeline huấn luyện và đánh giá đầy đủ còn đang phát triển. Các kiểm thử dùng dữ liệu giả không chứng minh hiệu quả phát hiện cơn.

Không đưa EEG, thông tin bệnh nhân, bảng đường dẫn cục bộ hay checkpoint lên Git. Kết quả và Grad-CAM phục vụ nghiên cứu, chưa được xác nhận cho quyết định lâm sàng.

## Nguồn dữ liệu

- [CHB-MIT Scalp EEG Database](https://physionet.org/content/chbmit/)
- [Siena Scalp EEG Database](https://physionet.org/content/siena-scalp-eeg/)
