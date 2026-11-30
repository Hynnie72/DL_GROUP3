# setup.md

## 1. Yêu cầu môi trường

Project được lập trình bằng Python và PyTorch. Môi trường đã sử dụng để huấn luyện:

- NVIDIA RTX 4050 Laptop GPU.
- CUDA 12.1.
- PyTorch 2.5.1.
- VRAM khoảng 6 GB.

Quá trình huấn luyện (`train.py`) và đánh giá (`evaluate.py`) có thể chạy bằng CPU nhưng sẽ chậm hơn đáng kể. Riêng module benchmark (`performance_benchmark.py`) yêu cầu GPU CUDA và không hỗ trợ chạy trên CPU.

Các thư viện chính được sử dụng:

- `numpy`
- `pandas`
- `torch`
- `torchvision`
- `timm`
- `Pillow`
- `matplotlib`
- `tqdm`
- `reportlab`
- `psutil`

## 2. Cài đặt

Tạo và kích hoạt môi trường Python:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Cài đặt các thư viện cần thiết:

```powershell
pip install numpy pandas torch torchvision timm pillow matplotlib tqdm reportlab psutil
```

Nếu máy có GPU NVIDIA, cần cài PyTorch phiên bản tương thích với driver và CUDA đang sử dụng.

## 3. Chuẩn bị dữ liệu

Thư mục dữ liệu hiện tại có cấu trúc gần giống:

```text
data/
└── CXR8/
    └── CXR8/
        ├── Data_Entry_2017_v2020.csv
        ├── train_val_list.txt
        ├── test_list.txt
        └── images/
```

Mặc định, `train.py` và `evaluate.py` đọc dữ liệu theo đường dẫn Windows đã cấu hình trong mã nguồn (`d:\coursework\data\CXR8\CXR8\...`). Trên máy khác, cần truyền đường dẫn bằng tham số dòng lệnh hoặc biến môi trường. Ngoài ra, `train.py` mặc định lưu artifact vào `artifact/<exp_name>/`, còn `evaluate.py` và `report_pdf.py` mặc định lưu báo cáo vào `outputs/experiment/`.

## 4. Các biến môi trường

Project hỗ trợ các biến sau:

```text
CXR_DATA_CSV
CXR_IMAGES_ROOT
CXR_TRAIN_LIST
CXR_TEST_LIST
CXR_TRAINED_DIR
CXR_ARTIFACT_DIR
CXR_CHECKPOINT
```

Ví dụ trên PowerShell:

```powershell
$env:CXR_DATA_CSV="D:\data\CXR8\CXR8\Data_Entry_2017_v2020.csv"
$env:CXR_IMAGES_ROOT="D:\data\CXR8\CXR8\images"
$env:CXR_TRAIN_LIST="D:\data\CXR8\CXR8\train_val_list.txt"
$env:CXR_TEST_LIST="D:\data\CXR8\CXR8\test_list.txt"
```

## 5. Kiểm tra pipeline

Chạy smoke test để kiểm tra dataset, forward pass, loss, backward, metric và checkpoint:

```powershell
python src/smoke_test.py
```

Nếu thông báo `ALL SMOKE TESTS PASSED`, các phần cơ bản của pipeline hoạt động bình thường.

## 6. Huấn luyện

Huấn luyện mặc định:

```powershell
python src/train.py --exp_name experiment
```

Ví dụ huấn luyện bằng MAE không augmentation:

```powershell
python src/train.py --loss mae --augment_strategy none --exp_name exp1_mae_noaug
```

Ví dụ huấn luyện bằng MSE và strong augmentation:

```powershell
python src/train.py --loss mse --augment_strategy strong --exp_name exp4_mse_strongaug
```

Chạy thử nhanh trên CPU:

```powershell
python src/train.py --epochs 1 --batch_size 4 --num_workers 0 --device cpu --exp_name smoke_test
```

Các tham số thường dùng:

- `--epochs`: số epoch.
- `--batch_size`: kích thước batch.
- `--lr`: learning rate.
- `--loss`: `mae` hoặc `mse`.
- `--augment_strategy`: `none`, `standard` hoặc `strong`.
- `--device`: `auto`, `cuda` hoặc `cpu`.
- `--resume`: tiếp tục huấn luyện từ latest checkpoint.
- `--max_batches`: giới hạn batch mỗi epoch để test nhanh.

Tiếp tục huấn luyện từ checkpoint gần nhất:

```powershell
python src/train.py --resume --exp_name experiment
```

## 7. Đánh giá

Đánh giá checkpoint mặc định:

```powershell
python src/evaluate.py
```

Chỉ định checkpoint và dữ liệu:

```powershell
python src/evaluate.py --checkpoint trained_model/experiment/best_model.pth --data_csv data/CXR8/CXR8/Data_Entry_2017_v2020.csv --images_root data/CXR8/CXR8/images --test_list data/CXR8/CXR8/test_list.txt
```

Lưu prediction và báo cáo JSON:

```powershell
python src/evaluate.py --predictions_csv outputs/experiment/test_predictions.csv --report_json outputs/experiment/evaluation.json
```

Mặc định, script đánh giá tạo PDF tại `outputs/experiment/evaluation_report.pdf`.

## 8. Tạo báo cáo PDF

Chạy từ thư mục gốc (mặc định xuất ra `outputs/experiment/final_report.pdf`):

```powershell
python src/report_pdf.py
```

Hoặc chỉ định đường dẫn đầu vào/đầu ra bằng tham số dòng lệnh:

```powershell
python src/report_pdf.py --output outputs/experiment/final_report.pdf
```

## 9. Benchmark hiệu suất

Project có module benchmark tại `src/performance_benchmark.py` (yêu cầu CUDA GPU). Có thể chạy nhanh với số batch giới hạn:

```powershell
python src/performance_benchmark.py --exp_name experiment --max_batches 20 --timed_iters 20
```
