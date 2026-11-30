# performance_benchmark.py

## Vai trò

`performance_benchmark.py` đánh giá hiệu suất inference và tài nguyên phần cứng của mô hình trên **CUDA GPU** (script không hỗ trợ chạy benchmark trên CPU).

Module này tách hiệu suất chạy thực tế khỏi metric MAE/RMSE/R² để:

- đo latency;
- đo throughput;
- theo dõi VRAM;
- so sánh FP32 và FP16;
- đo thời gian end-to-end trên test dataset.

## Nhóm chỉ số được đo

### Môi trường

- hệ điều hành;
- CPU;
- RAM;
- GPU;
- VRAM;
- CUDA;
- cuDNN;
- PyTorch.

### Dung lượng mô hình

- số tham số;
- kích thước state_dict;
- FP32 footprint;
- FP16 footprint;
- FLOPs/MACs cho một ảnh.

### Latency và throughput

Với từng batch size, script đo:

- cold start;
- mean latency;
- median latency;
- min/max;
- p90/p95/p99;
- ms/ảnh;
- ảnh/giây.

### VRAM

Script theo dõi:

- peak allocated memory;
- peak reserved memory;
- VRAM theo batch size;
- trường hợp OOM.

### Precision

Nền tảng CUDA có thể đo:

- FP32;
- FP16;
- BF16 tùy khả năng GPU.

### End-to-end

Benchmark trên ảnh thật đo riêng:

- đọc ảnh;
- tiền xử lý;
- CPU sang GPU;
- forward;
- GPU sang CPU;
- DataLoader overhead.

## Tham số quan trọng

- `--exp_name`: experiment cần benchmark.
- `--checkpoint`: checkpoint cụ thể.
- `--trained_dir`: thư mục chứa checkpoint.
- `--artifact_dir`: thư mục gốc lưu artifact.
- `--output_dir`: thư mục output cụ thể cho kết quả benchmark.
- `--ckpt_name`: tên checkpoint trong thư mục experiment (mặc định `best_model.pth`).
- `--batch_sizes`: danh sách batch size.
- `--precisions`: danh sách precision.
- `--timed_iters`: số lần đo latency.
- `--warmup_iters`: số lần warm-up.
- `--max_seconds_per_bs`: giới hạn thời gian đo cho mỗi batch size.
- `--monitor_interval`: chu kỳ lấy mẫu tài nguyên.
- `--skip_sweep`: bỏ phần benchmark theo batch size.
- `--skip_e2e`: bỏ phần chạy end-to-end trên tập test.
- `--no_plots`: không tạo biểu đồ.
- `--max_batches`: giới hạn batch end-to-end.
- `--device`: thiết bị chạy benchmark.

## Các file đầu ra

Mặc định được lưu tại `artifact/<exp_name>/performance/` (hoặc thư mục chỉ định qua `--output_dir`):

- `performance_report.txt`;
- `performance_report.json`;
- `latency_sweep.csv`;
- `latency_raw.csv`;
- `e2e_batch_timings.csv`;
- `resource_timeline.csv`;
- các biểu đồ: `perf_latency_hist.png`, `perf_batch_scaling.png`, `perf_vram_vs_batch.png`, `perf_e2e_breakdown.png`, `perf_resource_timeline.png`.
