# EEG-Based Seizure Detection Using EEGNet and Grad-CAM

Repo nghiên cứu phát hiện cơn động kinh từ EEG da đầu, hướng đến dùng CHB-MIT để phát triển mô hình và Siena để đánh giá ngoài.

> **Trạng thái: Đang phát triển.** Repo hiện có cấu hình thí nghiệm, tiện ích tái lập, kiểm tra EEGNet/metric/Grad-CAM và công cụ đọc nhãn cơn CHB-MIT, kiểm kê EDF, vẽ tín hiệu để rà soát nhãn.

## Tính năng

Phương án thực nghiệm đã xác định; pipeline hiện chưa được triển khai.

- So sánh hai nhánh tiền xử lý ICA và không ICA bằng EEGNet + Weighted Cross-Entropy.
- Baseline Logistic Regression.
- Grad-CAM so sánh `temporal_conv` (`block1.0` / `block1.1`) với lớp convolution cuối `final_conv` (`block2.1`).
- Đánh giá ngoài trên Siena sau khi đóng băng mô hình.

## Cấu trúc

```text
EEGNet-GradCAM/
├── configs/
│   ├── base.yaml
│   └── splits/
│       ├── fold_assignments.csv
│       └── outer_inner_folds.json
├── data/
├── docs/
│   └── protocol.md
├── outputs/
├── scripts/
│   ├── README.md
│   └── prepare_chbmit_labels.py
├── src/
│   ├── evaluation/
│   │   └── metrics.py
│   ├── explainability/
│   │   └── gradcam.py
│   ├── models/
│   ├── preprocessing/
│   │   └── chbmit_summary.py
│   ├── training/
│   └── utils/
│       └── reproducibility.py
├── tests/
│   ├── test_chbmit_summary.py
│   ├── test_eegnet_smoke.py
│   └── test_metrics.py
├── .gitignore
├── README.md
├── environment.yml
└── requirements.txt
```

## Môi trường máy cục bộ

Python 3.11.9 và Conda được khai báo trong `environment.yml`; các phiên bản thư viện được pin trong `requirements.txt`.

```bash
conda env create -f environment.yml
conda activate eegnet-gradcam
python -m pip check
```

PyTorch được pin ở phiên bản 2.8.0. Với CUDA, cần wheel phù hợp driver/phần cứng. Trên Apple Silicon, MPS có thể không bảo đảm kết quả xác định từng bit.

## Môi trường Google Colab

Trong notebook, clone repo rồi chuyển vào thư mục dự án. Tạo môi trường Python 3.11.9 riêng để khớp cấu hình; các lệnh sau cài dependencies đã pin:

```bash
!python -m pip install -q uv
!uv python install 3.11.9
!uv venv --python 3.11.9 .venv
!uv pip install --python .venv/bin/python -r requirements.txt
! .venv/bin/python -m pip check
```

## Kiểm tra mô hình, metric và Grad-CAM

Chạy toàn bộ unit test bằng môi trường dự án:

```bash
conda run -n eegnet-gradcam python -m unittest discover -s tests -v
```

- `tests/test_eegnet_smoke.py`: kiểm chứng `EEGNet` của TorchEEG với tensor giả `(2, 18, 1024)` và kiểm tra forward/backward hook Grad-CAM tại `temporal_conv`, `temporal_bn` và `final_conv` (bảo đảm gradient hữu hạn và gỡ hook sạch sẽ).
- `tests/test_metrics.py`: kiểm tra `compute_window_metrics` trả về `sensitivity`, `specificity`, `f1`, `accuracy`, `mcc` và `pr_auc` (khi truyền `y_score`).

## Tạo nhãn cơn và ảnh kiểm tra tín hiệu CHB-MIT

Chạy lệnh từ thư mục gốc repo sau khi tạo môi trường theo hướng dẫn ở trên. Dữ liệu phải được tải riêng từ PhysioNet; `--data-root` cần trỏ tới thư mục chứa các thư mục bệnh nhân (`chb01/`, `chb03/`...) với file `*-summary.txt` và EDF tương ứng.

```bash
conda run -n eegnet-gradcam python scripts/prepare_chbmit_labels.py \
  --data-root "/path/to/chbmit" \
  --output-dir outputs/kiem_tra_nhan_con \
  --min-plots 12
```

Thay `"/path/to/chbmit"` bằng đường dẫn thật; nếu dữ liệu nằm trong `data/chbmit` của repo, dùng `--data-root data/chbmit`. Lệnh tạo `kiem_ke_ban_ghi.csv` (danh sách bản ghi và trạng thái kiểm tra), `nhan_cac_con.csv` (nhãn cơn theo giây và mẫu), `danh_sach_anh_kiem_tra.csv` (các ảnh đã chọn và trạng thái), cùng ảnh trong `anh_kiem_tra_con/`. Nếu chỉ có summary mà chưa có EDF, bảng nhãn vẫn được tạo nhưng ảnh sẽ không được vẽ.

## Seed và tái lập

Seed mặc định là `42` trong `configs/base.yaml`. `src/utils/reproducibility.py` cung cấp `set_seed` và `seed_worker`; pipeline cần gọi `set_seed(42, deterministic=True)` trước khi khởi tạo dataset, model và DataLoader. Đặt `PYTHONHASHSEED=42` trước khi khởi chạy tiến trình Python.

## Dữ liệu

Đặt dữ liệu được phép sử dụng trong `data/`. Không commit EEG, thông tin định danh, checkpoint hay thông tin đăng nhập. Người dùng tự tải CHB-MIT và Siena từ nguồn được cấp phép và tuân thủ điều kiện sử dụng của PhysioNet.

Mã nguồn được cung cấp cho mục đích học tập và nghiên cứu. Người dùng có trách nhiệm tuân thủ điều kiện sử dụng của CHB-MIT, Siena EEG và PhysioNet.

### Kiểm chứng EEGNet và metric mức cửa sổ

Chạy unit test bằng môi trường dự án:

~~~bash
conda run -n eegnet-gradcam python -m unittest discover -s tests -v
~~~

Smoke test tạo tensor giả (2, 18, 1024) rồi thêm chiều singleton theo giao diện đầu vào EEGNet của TorchEEG; test xác nhận đầu ra có hai lớp và hữu hạn. Hàm compute_window_metrics nhận nhãn thật và dự đoán cho từng cửa sổ (0 = không co giật, 1 = co giật), rồi trả sensitivity, specificity, F1 và accuracy. Mỗi cửa sổ được tính một lần; nếu tập nhãn không có ví dụ của một lớp, sensitivity hoặc specificity tương ứng bằng 0.0. Đây chỉ là kiểm tra giao diện bằng tensor giả, không phải kết quả đánh giá EEG.
