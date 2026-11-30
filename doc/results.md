# results.md

## Tóm tắt thí nghiệm chính

Thí nghiệm mặc định sử dụng:

- loss: MAE;
- augmentation: standard;
- checkpoint: `trained_model/experiment/best_model.pth`.

| Thông số | Giá trị |
|---|---:|
| Epoch đã huấn luyện (`epochs_trained` trong `summary.json`) | 28 |
| Epoch tốt nhất | 28 |
| Best validation MAE | 3.157 tuổi |
| Test MAE | 4.856 tuổi |
| Test MSE | 40.906 |
| Test RMSE | 6.396 tuổi |
| Test R² | 0.847 |

> Lưu ý: `training_history.csv` ghi nhận đủ 30 epoch huấn luyện; `summary.json` ghi `epochs_trained = 28` do `train.py` lưu trường này theo `best_epoch`.

## Kết quả đánh giá chi tiết

Một kết quả đánh giá bổ sung trên 1.932 mẫu ghi nhận:

| Metric | Giá trị |
|---|---:|
| MAE | 5.156 tuổi |
| Median absolute error | 4.192 tuổi |
| RMSE | 6.743 tuổi |
| R² | 0.815 |
| Explained variance | 0.816 |
| Mean signed error | +0.418 tuổi |
| Pearson correlation | 0.904 |
| Spearman correlation | 0.896 |

Mean signed error dương cho thấy mô hình có xu hướng dự đoán cao hơn tuổi thật một lượng nhỏ theo trung bình.

## Sai số theo ngưỡng

Trong tập đánh giá 1.932 mẫu:

| Sai số tuyệt đối | Tỷ lệ |
|---|---:|
| Không quá 1 tuổi | 14.18% |
| Không quá 3 tuổi | 38.15% |
| Không quá 5 tuổi | 56.57% |
| Không quá 10 tuổi | 87.63% |

## So với baseline

Baseline dự đoán tuổi bằng mean của tập target:

- MAE: `12.314 tuổi`;
- RMSE: `15.696 tuổi`.

Baseline dự đoán bằng median:

- MAE: `12.228 tuổi`;
- RMSE: `15.740 tuổi`.

Mô hình tốt hơn đáng kể so với baseline mean/median.

## Kết quả theo subgroup

| Subgroup | Số mẫu | MAE | RMSE | R² |
|---|---:|---:|---:|---:|
| Nam | 753 | 5.569 tuổi | 7.263 tuổi | 0.811 |
| Nữ | 1179 | 4.893 tuổi | 6.388 tuổi | 0.774 |
| View PA | 850 | 4.473 tuổi | 5.863 tuổi | 0.863 |
| View AP | 1082 | 5.693 tuổi | 7.360 tuổi | 0.777 |

Mô hình hoạt động tốt hơn trên View PA trong kết quả phân nhóm này.

## Calibration

Quan hệ fitted:

```text
prediction = 0.831 * target + 8.838
```

Slope nhỏ hơn `1` cho thấy mô hình có xu hướng compress prediction gần khoảng trung tâm.

## Phân bố sai số

- median absolute error: `4.192 tuổi`;
- sai số tuyệt đối lớn nhất: `34.563 tuổi`;
- absolute error percentile 95: `13.311 tuổi`.

Các prediction outlier tồn tại ở hai phần đuôi phân bố sai số.

## Hiệu suất inference

Một lần đo ghi nhận:

- batch size `16`;
- 1.932 mẫu;
- inference khoảng `21.57 giây`;
- khoảng `89.55 mẫu/giây`;
- peak VRAM khoảng `452.96 MiB`.

## Các file kết quả

- `outputs/experiment/summary.json`;
- `outputs/experiment/evaluation_001.json`;
- `outputs/experiment/training_history.json`;
- `outputs/experiment/training_history.csv`;
- `outputs/experiment/test_predictions.csv`;
- `outputs/experiment/train.log`;
- `outputs/experiment/evaluation_report.pdf`.

## Lưu ý khi báo cáo

Các kết quả test MAE khác nhau có thể đến từ test split khác nhau:

- `summary.json`: MAE `4.856 tuổi`;
- một lần evaluate 1.932 mẫu: MAE `5.156 tuổi`.

Khi trình bày, cần ghi rõ checkpoint, test split và số mẫu để tránh so sánh không cùng điều kiện.
