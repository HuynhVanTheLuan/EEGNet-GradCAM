# EEG-Based Seizure Detection Using EEGNet and Grad-CAM

Repo nghiên cứu phát hiện cơn động kinh từ EEG da đầu, hướng đến dùng CHB-MIT để phát triển mô hình và Siena để đánh giá ngoài.

> **Status: Early development.** Hiện repo gồm cấu hình nền và tiện ích hỗ trợ tái lập thí nghiệm.

## Tính năng

Phương án thực nghiệm đã xác định; pipeline hiện chưa được triển khai.

- So sánh hai nhánh tiền xử lý ICA và không ICA bằng EEGNet + Weighted Cross-Entropy.
- Baseline Logistic Regression.
- Grad-CAM so sánh temporal convolution với lớp convolution cuối.
- Đánh giá ngoài trên Siena sau khi đóng băng mô hình.

## Cấu trúc

```text
EEGNet-GradCAM/
├── configs/
│   └── base.yaml
├── data/
├── docs/
│   └── protocol.md
├── outputs/
├── scripts/
│   └── README.md
├── src/
│   ├── evaluation/
│   ├── explainability/
│   ├── models/
│   ├── preprocessing/
│   ├── training/
│   └── utils/
│       └── reproducibility.py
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

Kiểm tra runtime GPU bằng `!nvidia-smi`. Chọn bản PyTorch tương thích với driver nếu cần dùng CUDA; ghi nhận phiên bản Python, PyTorch, phần cứng và driver cho mỗi lần chạy.

## Seed và tái lập

Seed mặc định là `42` trong `configs/base.yaml`. `src/utils/reproducibility.py` cung cấp `set_seed` và `seed_worker`; pipeline cần gọi `set_seed(42, deterministic=True)` trước khi khởi tạo dataset, model và DataLoader. Đặt `PYTHONHASHSEED=42` trước khi khởi chạy tiến trình Python. Repo hiện chưa có entry point huấn luyện/đánh giá để gọi các hàm này.

## Cách sử dụng

Repo chưa có lệnh chạy tiền xử lý, huấn luyện hoặc đánh giá. Cấu hình môi trường có thể cài và kiểm tra độc lập như hướng dẫn trên; các thí nghiệm sẽ được hướng dẫn khi entry point được thêm.

## Dữ liệu

Đặt dữ liệu được phép sử dụng trong `data/`. Không commit EEG, thông tin định danh, checkpoint hay thông tin đăng nhập. Người dùng tự tải CHB-MIT và Siena từ nguồn được cấp phép và tuân thủ điều kiện sử dụng của PhysioNet.

Mã nguồn được cung cấp cho mục đích học tập và nghiên cứu. Người dùng có trách nhiệm tuân thủ điều kiện sử dụng của CHB-MIT, Siena EEG và PhysioNet.

### Kiểm chứng EEGNet và metric mức cửa sổ

Chạy unit test bằng môi trường dự án:

~~~bash
conda run -n eegnet-gradcam python -m unittest discover -s tests -v
~~~

Smoke test tạo tensor giả (2, 18, 1024) rồi thêm chiều singleton theo giao diện đầu vào EEGNet của TorchEEG; test xác nhận đầu ra có hai lớp và hữu hạn. Hàm compute_window_metrics nhận nhãn thật và dự đoán cho từng cửa sổ (0 = không co giật, 1 = co giật), rồi trả sensitivity, specificity, F1 và accuracy. Mỗi cửa sổ được tính một lần; nếu tập nhãn không có ví dụ của một lớp, sensitivity hoặc specificity tương ứng bằng 0.0. Đây chỉ là kiểm tra giao diện bằng tensor giả, không phải kết quả đánh giá EEG.
