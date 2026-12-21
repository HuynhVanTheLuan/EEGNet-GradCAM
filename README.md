# Phát hiện cơn động kinh từ EEG bằng EEGNet và Grad-CAM

Dự án nghiên cứu phân loại cửa sổ EEG có cơn và không có cơn. CHB-MIT dùng để phát triển mô hình, Siena dùng để đánh giá ngoài trên bệnh nhân chưa tham gia phát triển.

> **Trạng thái đang phát triển.** Đã có công cụ kiểm kê, tiền xử lý CHB-MIT, kiểm tra chia tập, EEGNet và Grad-CAM ở mức kiểm thử. Đã có bộ tạo cửa sổ và DataLoader đọc theo nhu cầu. Pipeline huấn luyện và đánh giá đầy đủ đang được phát triển.

## Phương án nghiên cứu

- Sáu nhóm bệnh nhân CHB-MIT, chia ba fold theo bệnh nhân.
- Bandpass 0,5–40 Hz, 18 kênh bipolar, 256 Hz. Cửa sổ 4 giây, stride 0,5 giây.
- So sánh EEGNet với Weighted Cross-Entropy trên hai nhánh có ICA và không ICA.
- Baseline Logistic Regression trên công suất các dải tần.
- Đánh giá accuracy, sensitivity, specificity và F1 theo bệnh nhân.
- Grad-CAM tại lớp convolution cuối. Đánh giá Siena sau khi khóa mô hình.

Xem [giao thức nghiên cứu](docs/protocol.md) để biết quy trình và giới hạn.

## Cấu trúc thư mục

```text
EEGNet-GradCAM/
├── configs/
│   ├── base.yaml
│   └── splits/
│       ├── fold_assignments.csv
│       └── outer_inner_folds.json
├── docs/
│   └── protocol.md
├── scripts/
│   ├── prepare_chbmit_labels.py
│   ├── preprocess_chbmit_no_ica.py
│   ├── preprocess_chbmit_ica.py
│   └── validate_patient_splits.py
├── src/
│   ├── evaluation/
│   │   └── metrics.py
│   ├── explainability/
│   │   └── gradcam.py
│   ├── preprocessing/
│   │   ├── chbmit_summary.py
│   │   ├── filtering.py
│   │   ├── ica.py
│   │   └── split_validation.py
│   └── utils/
│       └── reproducibility.py
├── tests/
│   ├── test_chbmit_preprocessing.py
│   ├── test_chbmit_summary.py
│   ├── test_eegnet_smoke.py
│   ├── test_metrics.py
│   └── test_patient_splits.py
├── data/                   # Dữ liệu cục bộ
├── outputs/                # Kết quả chạy cục bộ
├── environment.yml
├── requirements.txt
└── README.md
```

Cây hiển thị các file chính. `data/` và `outputs/` được Git bỏ qua, ngoại trừ file giữ thư mục.

## Môi trường cục bộ

Dùng Python 3.11.9 và các phiên bản thư viện trong `requirements.txt`.

```bash
conda env create -f environment.yml
conda activate eegnet-gradcam
python -m pip check
python -m unittest discover -s tests -v
```

## Google Colab

Trong Colab, chọn **Runtime → Change runtime type → GPU** khi cần huấn luyện. GPU có thể không được cấp ở mọi phiên. Các lệnh dưới đây tạo môi trường Python riêng để khớp phiên bản dự án.

Chạy trong các cell theo thứ tự.

```python
!git clone https://github.com/HuynhVanTheLuan/EEGNet-GradCAM.git
%cd /content/EEGNet-GradCAM
```

```python
!python -m pip install -q uv
!uv python install 3.11.9
!uv venv --python 3.11.9 .venv
!uv pip install --python .venv/bin/python -r requirements.txt
!uv pip check --python .venv/bin/python
```

```python
!.venv/bin/python -m unittest discover -s tests -v
!.venv/bin/python scripts/validate_patient_splits.py
```

Nếu dùng GPU, kiểm tra bằng `!nvidia-smi`. Khi cần đọc dữ liệu trên Drive được phép sử dụng, mount Drive rồi trỏ `--data-root` tới thư mục chứa các thư mục CHB-MIT.

```python
from google.colab import drive
drive.mount("/content/drive")
```

Các lệnh Colab chưa được kiểm chứng trong runtime của nhóm. Khi huấn luyện, dùng cùng cấu hình và seed của dự án. Pipeline huấn luyện hoàn chỉnh chưa có lệnh chạy.

## Dữ liệu và tiền xử lý

Tải dữ liệu từ PhysioNet theo điều kiện sử dụng. Thay `/path/to/chbmit` bằng đường dẫn thật. Chạy từ thư mục gốc repo bằng Python của môi trường dự án.

```bash
python scripts/prepare_chbmit_labels.py --data-root /path/to/chbmit
python scripts/validate_patient_splits.py --inventory outputs/kiem_tra_nhan_con/kiem_ke_ban_ghi.csv
python scripts/preprocess_chbmit_no_ica.py --data-root /path/to/chbmit --limit-recordings 1
```

Trong Colab, thay `python` bằng `.venv/bin/python` và thêm `!` trước mỗi lệnh. Lệnh lọc trên chỉ chạy thử một bản ghi. Hướng dẫn xử lý toàn bộ và fit ICA theo fold nằm trong [giao thức](docs/protocol.md). ICA cần rà soát thành phần trên dữ liệu train trước khi áp dụng.

## Tạo cửa sổ và DataLoader

Xem [hướng dẫn chuẩn hóa và đọc theo nhu cầu](docs/protocol.md#cửa-sổ-và-dataloader) để chuẩn bị thống kê theo fold cho hai nhánh. EEGNet sử dụng [TorchEEG](https://github.com/torcheeg/torcheeg).

## Seed và kiểm thử

Seed mặc định là `42` trong `configs/base.yaml`. Dùng `set_seed(42, deterministic=True)` từ `src/utils/reproducibility.py` trước khi khởi tạo mô hình và DataLoader. Đặt `PYTHONHASHSEED=42` trước khi khởi chạy tiến trình Python nếu cần tái lập.

- Kiểm thử EEGNet và Grad-CAM dùng tensor giả để kiểm tra kích thước đầu ra và gradient.
- Kiểm thử metric kiểm tra sensitivity, specificity, F1 và accuracy.
- Kiểm thử chia tập phát hiện trùng nhóm giữa các tập trong cùng fold và sai lệch manifest.

Kết quả unit test chưa xác nhận hiệu quả phát hiện cơn trên dữ liệu thật.

## Nguồn dữ liệu và lưu ý

- [CHB-MIT Scalp EEG Database](https://physionet.org/content/chbmit/)
- [Siena Scalp EEG Database](https://physionet.org/content/siena-scalp-eeg/)

Không đưa EEG, thông tin bệnh nhân, bảng đường dẫn cục bộ hoặc checkpoint lên Git. Kết quả và Grad-CAM phục vụ nghiên cứu, chưa được xác nhận cho quyết định lâm sàng.
