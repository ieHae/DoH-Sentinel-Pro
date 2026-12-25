# DT027 · DoH Sentinel Pro

Ứng dụng nghiên cứu phân loại lưu lượng DoH. Mã ứng dụng nằm trong **backend/** và **frontend/**. Mã tái lập nằm trong **reproduction/**. Bảng, hình và sơ đồ kèm nguồn nằm trong [docs/minh_chung](docs/minh_chung/MANIFEST.csv).

## Cài đặt và chạy

Trên Windows, dùng Python 3.8 x64. Nhận bản đầy đủ **DT027_SUBMISSION_FINAL** qua kênh nộp bài của nhóm, hoặc chép **models/**, **research/** và **data/demo/** từ bản đầy đủ vào gốc bản clone. Các thư mục này cung cấp checkpoint, preprocessing, kết quả mà API đọc lúc khởi động và fixture kiểm thử. Người nộp cần gửi kèm đường dẫn tải tài nguyên cho giảng viên. Npcap chỉ cần cho live capture.

~~~powershell
py -3.8 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\START_PRO.ps1
~~~

Mở http://127.0.0.1:8766. Khi server đang chạy, mở PowerShell khác và chạy **.\VERIFY_APP.ps1**. Dùng **.\.venv\Scripts\python.exe -B -m unittest discover -s backend/tests** cho bộ kiểm thử đơn vị. Xem [hướng dẫn tái lập](docs/REPRODUCE.md) để chuẩn bị CSV nguồn, chọn interpreter và chạy lại BiLSTM hoặc Random Forest.
