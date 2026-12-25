# Tái chạy nghiên cứu DT027

Chuẩn bị bốn CSV CIRA từ [nguồn UNB](https://www.unb.ca/cic/datasets/dohbrw-2020.html): l1-doh.csv, l1-nondoh.csv, l2-benign.csv và l2-malicious.csv. Đặt chúng trong **data/Total_CSVs** hoặc cung cấp đường dẫn riêng.

~~~powershell
$py = '.\runtime\python38_portable\python.exe'
$data = (Resolve-Path '.\data\Total_CSVs').Path
& $py backend/shared_cascade_experiment.py --data-dir $data --output-dir runs/shared_replay --epochs 12 --patience 3
$env:DT027_DATA_DIR = $data
& $py backend/pro/train_direct3_rf.py
~~~

Nếu cài từ mã nguồn, trỏ **$py** tới **.venv\Scripts\python.exe**. Mỗi lần chạy ghi kết quả mới vào **runs/**. Đối chiếu split, fingerprint và metric trong [manifest BiLSTM](../research/shared_cascade_v1/SPLIT_MANIFEST.json) và [kết quả RF](../research/pro/direct3_rf_v1/RESULT.json).

Pipeline Phase 5–6, các giả thuyết đối chiếu bài báo và lệnh gốc nằm trong [tài liệu pipeline](../reproduction/PIPELINE_README.md). Các chế độ resume lịch sử cần cây output gốc và có thể yêu cầu truyền đường dẫn dữ liệu. Cài thêm matplotlib và statsmodels theo [phụ thuộc nghiên cứu](../reproduction/requirements.txt) khi cần chạy phân tích hoặc sinh hình. Các lệnh huấn luyện được cung cấp để người đọc tái chạy, kết quả nghiệm thu kèm bản nộp lấy từ checkpoint và dự đoán thực tế đã lưu.

Nguồn chính gồm [bài DT027 2023](https://doi.org/10.1561/116.00000058), [nghiên cứu APSIPA 2021](https://www.apsipa.org/proceedings/2021/pdfs/0001903.pdf) và [DoHLyzer](https://github.com/ahlashkari/DoHLyzer). Thông tin sử dụng dữ liệu và giấy phép từng nguồn nằm trong [dataset registry](../research/pro/DATASET_REGISTRY.json) và [runbook](../MULTI_DATASET_RUNBOOK.md).
