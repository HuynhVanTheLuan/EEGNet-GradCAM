# Scripts

Đặt các entry point chạy pipeline tại đây:

- `prepare_chbmit_labels.py`: Đọc các file `*-summary.txt`, tạo bảng nhãn (giây → mẫu tại 256 Hz), kiểm kê EDF và vẽ ảnh đối chiếu nhãn với tín hiệu. Dùng `--data-root` để chỉ tới thư mục CHB-MIT trên máy; cần có EDF để tạo ảnh.

- `preprocess_chbmit_no_ica.py`: lọc và lưu nhánh không ICA.
- `preprocess_chbmit_ica.py`: fit và áp dụng ICA theo fold sau rà soát. Xem `docs/protocol.md` để chạy tiền xử lý.
