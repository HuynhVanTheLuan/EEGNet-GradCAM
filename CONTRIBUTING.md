# Quy trình làm việc nhóm

## Bắt đầu

Clone repo:

```bash
git clone https://github.com/HuynhVanTheLuan/EEGNet-GradCAM.git
cd EEGNet-GradCAM
```

Nếu đã có repo trên máy, cập nhật `main` trước khi bắt đầu. Hãy commit hoặc cất các thay đổi đang làm trước khi chuyển nhánh:

```bash
git switch main
git pull --ff-only origin main
```

## Vị trí lưu file

- `src/`: mã nguồn và các module xử lý.
- `configs/`: cấu hình thí nghiệm.
- `scripts/`: script chạy pipeline.
- `notebooks/`: notebook khám phá dữ liệu hoặc thử nghiệm nhanh; tạo thư mục khi cần.
- `docs/`: giao thức và tài liệu kỹ thuật.
- `reports/`: báo cáo, bảng và hình kết quả đã chọn; tạo thư mục khi cần.
- `data/`: dữ liệu cục bộ; không commit EEG gốc hoặc thông tin bệnh nhân.
- `outputs/`: kết quả chạy, checkpoint và log; mặc định không đưa lên GitHub.

## Tạo nhánh và gửi thay đổi

Tạo nhánh riêng cho từng đầu việc:

```bash
git switch -c feature/mo-ta-cong-viec
```

Sau khi sửa file, kiểm tra và chỉ thêm các file liên quan:

```bash
git status --short
git add đường/dẫn/đến/file
git diff --cached
git commit -m "Mô tả ngắn thay đổi"
git push -u origin feature/mo-ta-cong-viec
```

Mở Pull Request trên GitHub để nhóm review trước khi merge vào `main`. Không push trực tiếp lên `main`.

Trước khi commit, kiểm tra để chắc chắn không đưa lên GitHub dữ liệu EEG, thông tin bệnh nhân, token, mật khẩu hoặc checkpoint lớn.
