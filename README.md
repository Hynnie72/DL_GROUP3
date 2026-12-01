# Dự đoán tuổi bệnh nhân từ ảnh X-quang ngực

Project sử dụng ảnh X-quang ngực và metadata của NIH ChestX-ray14 để dự đoán tuổi bệnh nhân bằng mô hình hồi quy.

Model đã train trong bài: https://drive.google.com/drive/folders/1fjrFGC0GbL4XoiDWgRdNVh87ib5qIRWU?usp=drive_link

## Mô hình

- Backbone: `EfficientNetV2-S`.
- Metadata gồm giới tính, tư thế chụp và 14 nhãn Finding Labels.
- Metadata được mã hóa thành vector 16 chiều.
- Mô hình kết hợp đặc trưng ảnh sơ cấp, đặc trưng metadata và đặc trưng ảnh trễ thông qua gating fusion.
- Đầu ra là một giá trị tuổi liên tục.

## Cấu trúc thư mục

```text
src/
  train.py
  dataset.py
  model.py
  evaluate.py
  report_pdf.py
  performance_benchmark.py
  smoke_test.py
  utils.py
data/
trained_model/
outputs/
doc/
  setup.md
  dataset.md
  model.md
  train.md
  evaluate.md
  report_pdf.md
  performance_benchmark.md
  smoke_test.md
  utils.md
  results.md
```

## Tài liệu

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

## Chạy nhanh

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
