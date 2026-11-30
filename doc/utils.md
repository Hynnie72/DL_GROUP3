# utils.py

## Vai trò

`utils.py` chứa các hàm dùng chung cho training, evaluation và checkpoint.

## Logging

`get_logger()` tạo logger ghi ra console và có thể ghi ra file log.

## Reproducibility

`set_seed()` đặt seed cho:

- Python `random`;
- NumPy;
- PyTorch;
- CUDA.

Các tùy chọn cuDNN được đặt để giảm sự thay đổi kết quả.

## Metric

`compute_metrics()` tính:

- MAE;
- MSE;
- RMSE;
- R².

Metric đầu vào là mảng prediction và target một chiều.

## L1 regularization

`compute_l1_loss(model, lambda_l1, exclude_bn=True, exclude_bias=True)` tính L1 penalty trên trọng số trainable:

- mặc định bỏ qua tham số BatchNorm (`exclude_bn=True`);
- mặc định bỏ qua bias (`exclude_bias=True`);
- giá trị `lambda_l1` được truyền vào từ caller (trong `train.py`, cờ `--lambda_l1` mặc định là `1e-5` khi bật `--use_l1`).

## Checkpoint

`save_checkpoint()` lưu state bằng cơ chế file tạm và rename.

`load_checkpoint()` nạp:

- model state;
- optimizer state;
- scheduler state;
- epoch;
- best MAE;
- early stopping counter;
- cấu hình training.

## Training history

`TrainingHistory` lưu lịch sử từng epoch và hỗ trợ xuất:

- JSON;
- CSV.

## Biểu đồ training

`plot_training_curves()` tạo **4 biểu đồ** (`<experiment_name>_loss.png`, `<experiment_name>_mae.png`, `<experiment_name>_mse.png`, `<experiment_name>_lr.png`) trong thư mục `artifact_dir` được truyền vào (mặc định khi gọi từ `train.py` là `artifact/<exp_name>/`).

## Tiện ích khác

`utils.py` còn cung cấp:

- `get_device()`: chọn CUDA nếu khả dụng và được ưu tiên, ngược lại dùng CPU;
- `count_parameters()`: đếm số tham số trainable của mô hình;
- `check_nan_inf()`: kiểm tra và cảnh báo nếu tensor chứa `NaN` hoặc `Inf`;
- `format_time()`: định dạng thời gian theo `mm:ss` hoặc `hh:mm:ss`.
