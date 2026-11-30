# evaluate.py

## Vai trò

`evaluate.py` nạp checkpoint đã huấn luyện, chạy suy luận trên tập test và xuất các metric đánh giá cùng báo cáo.

Script đọc cấu hình lưu trong checkpoint để khôi phục:

- kích thước ảnh;
- chế độ grayscale/RGB;
- metadata dimension;
- cột target;
- giới hạn tuổi;
- kiến trúc mô hình.

## Luồng xử lý

```text
Nạp checkpoint
  -> Khôi phục model
  -> Tạo test dataset
  -> Chạy inference
  -> Tính metric
  -> Tính confidence interval
  -> Xuất predictions CSV và báo cáo JSON/PDF
```

## Các chỉ số chính

### Metric hồi quy

- MAE (`mae_years`).
- RMAE (`rmae_percent`).
- Median absolute error (`median_absolute_error_years`).
- MSE (`mse_years_squared`).
- RMSE (`rmse_years`).
- R² (`r2`).
- Explained variance (`explained_variance`).
- Mean signed error (`mean_error_bias_years_prediction_minus_target`).
- Độ lệch chuẩn phần dư (`residual_std_years_population`).
- Sai số tuyệt đối lớn nhất (`max_absolute_error_years`).
- MAPE (`mape_percent`).
- sMAPE (`smape_percent`).
- Pearson correlation.
- Spearman correlation.

### Sai số theo ngưỡng

Script tính tỷ lệ mẫu có sai số tuyệt đối không vượt quá:

- 1 tuổi;
- 3 tuổi;
- 5 tuổi;
- 10 tuổi.

### Baseline

Mỗi kết quả được so sánh với baseline dự đoán:

- age mean;
- age median.

Điều này giúp xác định mô hình có thực sự học được quan hệ dữ liệu hay chỉ dự đoán giá trị trung tâm.

### Calibration

Script thực hiện hồi quy:

```text
prediction = slope * target + intercept
```

Slope gần `1` và intercept gần `0` là dấu hiệu calibration tốt.

## Đánh giá theo subgroup

Script tính metric riêng (`n`, `mae_years`, `rmse_years`, `r2`) cho:

- giới tính `M` và `F`;
- tư thế `PA` và `AP`;
- từng Finding Label trong 14 nhãn bệnh;
- 8 nhóm tuổi (`age_under_20`, `age_20_29`, `age_30_39`, `age_40_49`, `age_50_59`, `age_60_69`, `age_70_79`, `age_80_plus`).

## Tập test

Evaluation sử dụng `test_list.txt` hoặc file test tùy chỉnh được truyền bằng `--test_list`.

## Tham số dòng lệnh

Các tham số quan trọng:

- `--checkpoint`: checkpoint cần đánh giá (mặc định `trained_model/experiment/best_model.pth`).
- `--data_csv`: file metadata.
- `--images_root`: thư mục ảnh.
- `--test_list`: danh sách ảnh test.
- `--batch_size`: kích thước batch (mặc định `32`).
- `--num_workers`: số DataLoader worker (mặc định `0`).
- `--device`: `auto`, `cpu` hoặc `cuda` (mặc định `auto`).
- `--bootstrap_samples`: số lần bootstrap để tính khoảng tin cậy 95% (mặc định `500`, đặt `0` để tắt).
- `--predictions_csv`: lưu dự đoán từng mẫu (tùy chọn, mặc định không xuất).
- `--report_json`: lưu kết quả JSON đầy đủ (tùy chọn, mặc định không xuất).
- `--report_pdf`: lưu báo cáo PDF (mặc định `outputs/experiment/evaluation_report.pdf`).

## Ví dụ chạy

```powershell
python src/evaluate.py --checkpoint trained_model/experiment/best_model.pth --data_csv data/CXR8/CXR8/Data_Entry_2017_v2020.csv --images_root data/CXR8/CXR8/images --test_list data/CXR8/CXR8/test_list.txt --predictions_csv outputs/experiment/test_predictions.csv --report_json outputs/experiment/evaluation.json
```

## Các file đầu ra

Tùy tham số truyền vào, script có thể tạo:

- file JSON chứa metric và thống kê;
- file CSV chứa actual/predicted/error từng mẫu;
- PDF evaluation report;
- kết quả thống kê theo subgroup.
