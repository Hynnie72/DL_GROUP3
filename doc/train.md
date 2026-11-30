# train.py

## 1. Cấu hình huấn luyện mặc định

- seed: `42`;
- epochs: `30`;
- batch size: `32`;
- learning rate: `1e-4`;
- weight decay: `1e-4`;
- gradient clip: `1.0`;
- early stopping patience: `15`;
- image size: `224`;
- metadata dimension: `16`;
- metadata embedding dimension: `128`;
- fusion dimension: `256`;
- head dropout: `0.3`.

## 2. Loss function

Project hỗ trợ hai loss:

### MAE

```text
MAE = mean(abs(prediction - actual_age))
```

MAE phù hợp để tối ưu trực tiếp sai số tuyệt đối theo đơn vị tuổi.

### MSE

```text
MSE = mean((prediction - actual_age)^2)
```

MSE phạt sai số lớn nặng hơn MAE.

## 3. Optimizer

Project dùng AdamW. Mỗi tham số được phân nhóm:

- BatchNorm và bias không dùng weight decay;
- các tham số còn lại dùng weight decay `1e-4`.

## 4. Learning-rate scheduler

Mặc định dùng `ReduceLROnPlateau`:

- theo dõi validation MAE;
- patience: `5`;
- giảm learning rate với factor `0.5`;
- learning rate tối thiểu: `1e-7`.

Project cũng hỗ trợ cosine scheduler hoặc tắt scheduler.

## 5. Early stopping

Training dừng sớm khi validation MAE không cải thiện sau số epoch được cấu hình.

Mặc định, patience là `15`. Giá trị `0` dùng để tắt early stopping.

## 6. Reproducibility

Project đặt seed cho:

- Python;
- NumPy;
- PyTorch;
- CUDA.

Hàm `set_seed()` bật `cudnn.deterministic = True` và tắt `cudnn.benchmark = False`. Tuy nhiên, khi `train.py` phát hiện chạy trên CUDA GPU, script ghi đè `cudnn.benchmark = True` để tăng tốc độ huấn luyện với kích thước ảnh cố định.

## 7. Checkpoint

Project lưu các loại checkpoint sau trong `trained_dir/<exp_name>/`:

- `best_model.pth`: checkpoint có validation MAE tốt nhất;
- `latest_checkpoint.pth`: checkpoint phục vụ tiếp tục huấn luyện (lưu mỗi `--save_every` epoch, mặc định `1`);
- `epoch_XXXX.pth`: checkpoint sau từng epoch;
- `emergency_checkpoint.pth`: checkpoint khẩn cấp nếu bị ngắt giữa chừng bằng `KeyboardInterrupt`.

Checkpoint lưu:

- model state;
- optimizer state;
- scheduler state;
- `epoch`;
- `best_mae` (validation MAE tốt nhất);
- `best_epoch`;
- `early_stop_counter`;
- cấu hình training (`config`).

Checkpoint được ghi qua file `.tmp` rồi đổi tên để giảm nguy cơ file bị hỏng.

## 8. Kết quả sau huấn luyện

Sau khi kết thúc vòng lặp huấn luyện, `train.py` nạp lại `best_model.pth`, chạy đánh giá cuối trên tập test và lưu vào `artifact_dir/<exp_name>/` (mặc định `artifact/<exp_name>/`):

- `train.log`;
- `training_history.json` và `training_history.csv`;
- các biểu đồ `loss`, `mae`, `mse`, `lr`;
- `test_predictions.csv`;
- `summary.json`.

## 9. Đánh giá và benchmark chuyên sâu (script riêng)

Để phân tích chi tiết hơn sau huấn luyện, sử dụng các script riêng trong `src/`:

- `evaluate.py` (chi tiết tại [evaluate.md](evaluate.md)): tính đầy đủ metric hồi quy, khoảng tin cậy bootstrap, baseline, calibration và thống kê theo subgroup (giới tính, tư thế chụp, 14 Finding Labels và 8 nhóm tuổi).
- `performance_benchmark.py` (chi tiết tại [performance_benchmark.md](performance_benchmark.md)): đo hiệu năng inference trên CUDA GPU (FLOPs/MACs, latency, throughput, VRAM peak, FP32/FP16, end-to-end và resource timeline).
