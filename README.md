# Dự đoán tuổi bệnh nhân từ ảnh X-quang ngực

Project sử dụng ảnh X-quang ngực và metadata của NIH ChestX-ray14 để dự đoán tuổi bệnh nhân bằng mô hình hồi quy. Kèm theo là một ứng dụng Local Web (Streamlit) để kiểm thử mô hình đã huấn luyện.

Model đã train trong bài: https://drive.google.com/drive/folders/1fjrFGC0GbL4XoiDWgRdNVh87ib5qIRWU?usp=drive_link

## 1. Mô hình

- Tên lớp: `MetadataAwareEfficientNetV2`.
- Backbone: `EfficientNetV2-S`.
- Metadata gồm giới tính, tư thế chụp và 14 nhãn Finding Labels.
- Metadata được mã hóa thành vector 16 chiều.
- Mô hình kết hợp đặc trưng ảnh sơ cấp, đặc trưng metadata và đặc trưng ảnh trễ thông qua gating fusion.
- Đầu ra là một giá trị tuổi liên tục.

## 2. Cấu trúc thư mục

```text
project_root/
├── app.py                      # Ứng dụng Local Web (Streamlit)
├── requirements-web.txt        # Thư viện cho Local Web
├── src/
│   ├── train.py
│   ├── dataset.py
│   ├── model.py
│   ├── evaluate.py
│   ├── report_pdf.py
│   ├── performance_benchmark.py
│   ├── smoke_test.py
│   └── utils.py
├── data/
├── trained_model/
│   └── experiment/
│       └── best_model.pth
├── artifact/
├── outputs/
└── doc/
    ├── setup.md
    ├── dataset.md
    ├── model.md
    ├── train.md
    ├── evaluate.md
    ├── report_pdf.md
    ├── performance_benchmark.md
    ├── smoke_test.md
    ├── utils.md
    └── results.md
```

`app.py` đặt ở thư mục gốc dự án, ngang hàng với `src/`. Ứng dụng Local Web tách riêng, không sửa các file trong `src/`.

## 3. Tài liệu

- [Cài đặt và chạy project](doc/setup.md)
- [Dataset](doc/dataset.md)
- [Mô hình](doc/model.md)
- [Huấn luyện](doc/train.md)
- [Đánh giá](doc/evaluate.md)
- [Tạo báo cáo PDF](doc/report_pdf.md)
- [Benchmark hiệu suất](doc/performance_benchmark.md)
- [Smoke test](doc/smoke_test.md)
- [Tiện ích chung](doc/utils.md)
- [Kết quả thực nghiệm](doc/results.md)

## 4. Huấn luyện và đánh giá (chạy nhanh)

Chạy từ thư mục gốc:

```powershell
python src/train.py
python src/evaluate.py
python src/report_pdf.py
```

Lệnh huấn luyện có thể truyền tham số dữ liệu, mô hình và experiment:

```powershell
python src/train.py --loss mae --augment_strategy standard --exp_name experiment
```

Các checkpoint sau huấn luyện được lưu trong `trained_model/`. Mặc định, `train.py` lưu log/artifact vào `artifact/`, còn `evaluate.py`, `report_pdf.py` và kết quả thực nghiệm hiện có được lưu trong `outputs/`.

## 5. Local Web – kiểm thử mô hình

### 5.1. Cài thư viện

Mở PowerShell tại thư mục gốc dự án:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-web.txt
```

Nếu chưa có môi trường `.venv`, tạo mới bằng Python đã cài:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-web.txt
```

Lưu ý: nếu muốn dùng GPU, cần cài phiên bản PyTorch CUDA tương thích với môi trường GPU hiện có. Không cài đè PyTorch CUDA đang hoạt động nếu không cần thiết.

### 5.2. Chạy ứng dụng

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Streamlit sẽ hiển thị địa chỉ cục bộ, thường là `http://localhost:8501`.

### 5.3. Cách kiểm thử

1. Kiểm tra đường dẫn checkpoint ở thanh bên.
2. Tải ảnh X-quang định dạng PNG/JPG/JPEG/BMP.
3. Nhập giới tính, tư thế PA/AP và các nhãn bệnh lý.
4. Nếu biết tuổi thật, bật tùy chọn nhập tuổi thực tế.
5. Nhấn **Dự đoán tuổi**.
6. Lặp lại với nhiều ảnh. Khi có tuổi thật, ứng dụng tính MAE, MSE, RMSE và R² trên các mẫu đã nhập.
7. Tải bảng kết quả CSV nếu cần lưu báo cáo.

### 5.4. TensorBoard

Ứng dụng chỉ ghi TensorBoard khi có các mẫu đã nhập tuổi thực tế. Log được lưu tại `artifact/local_web_tensorboard/`.

Mở terminal thứ hai và chạy:

```powershell
.\.venv\Scripts\python.exe -m tensorboard.main --logdir artifact/local_web_tensorboard
```

Sau đó mở địa chỉ TensorBoard mà terminal cung cấp (thường là `http://localhost:6006`).

### 5.5. Quy ước đầu vào khớp mã nguồn nhóm

- Ảnh: grayscale, resize 224×224, normalize mean=0.5006 và std=0.2520.
- Metadata: 16 giá trị `[sex, view, 14 disease multi-hot]`.
- Sex: M=0, F=1.
- View: PA=0, AP=1.
- Nhãn bệnh lấy đúng thứ tự `FINDING_LABELS` trong `src/dataset.py`.
- Mô hình được khởi tạo với `metadata_dim=16`, `pretrained=False`, sau đó nạp `model_state_dict` từ checkpoint.

### 5.6. Giới hạn cần hiểu đúng

- Ứng dụng hiện hỗ trợ nhập từng ảnh để dự đoán và tích lũy kết quả trong phiên Streamlit.
- MAE/MSE/RMSE/R² chỉ có ý nghĩa khi nhập tuổi thực tế tương ứng. Nếu không có tuổi thật, ứng dụng chỉ hiển thị dự đoán và latency.
- Các chỉ số trên một vài ảnh nhập thủ công không thay thế đánh giá chính thức trên tập test cố định (`src/evaluate.py`).
- TensorBoard ở đây ghi các chỉ số đánh giá tích lũy và latency trung bình; không ghi lại lịch sử huấn luyện vì ứng dụng không huấn luyện model.
- Đây là công cụ học tập/thử nghiệm, không dùng để chẩn đoán hoặc ra quyết định y khoa.

### 5.7. Lưu ý trước khi demo

- Kiểm tra `src/model.py` trong dự án đúng với mã nguồn đã dùng tạo checkpoint.
- Đảm bảo checkpoint nằm đúng đường dẫn (mặc định `trained_model/experiment/best_model.pth`).
- Ảnh thử nghiệm và metadata phải hợp lệ.
- Không chia sẻ ảnh hoặc thông tin bệnh nhân thật khi chưa có quyền phù hợp.
