# smoke_test.py

## Vai trò

`smoke_test.py` kiểm tra toàn bộ chức năng cơ bản trước khi chạy training dài.

Test được chia thành các nhóm sau:

1. import các module;
2. encode Finding Labels;
3. khởi tạo và lấy sample dataset;
4. khởi tạo mô hình;
5. forward pass;
6. loss và backward;
7. tính metric;
8. lưu/nạp checkpoint;
9. tạo training history và biểu đồ.

## Chạy smoke test

Chạy từ thư mục gốc của project (vì script sử dụng đường dẫn tương đối tới `data\CXR8\CXR8\...`):

```powershell
python src/smoke_test.py
```

Kết quả thành công kết thúc bằng:

```text
ALL SMOKE TESTS PASSED
```

## Kiểm tra Dataset

Smoke test xác nhận:

- dataset có thể nạp CSV;
- một ảnh có thể đọc được;
- tensor ảnh có shape `[1, 224, 224]`;
- metadata có chiều `16`;
- target tuổi là tensor scalar.

## Kiểm tra mô hình

Smoke test khởi tạo mô hình với `pretrained=False`, tránh tải weights online.

Forward pass dùng batch hai mẫu:

```text
image:  [2, 1, 224, 224]
metadata: [2, 16]
output: [2, 1]
```

## Kiểm tra loss

Test chạy MAE và MSE, sau đó thực hiện backward để xác nhận graph gradient đầy đủ.

## Kiểm tra checkpoint

Smoke test lưu checkpoint vào thư mục tạm và nạp lại bằng model mới để xác nhận:

- state_dict khôi phục;
- epoch;
- best MAE;
- cấu hình cơ bản.

## Khi smoke test thất bại

- kiểm tra đường dẫn dataset;
- kiểm tra thư viện `torch`, `torchvision`, `timm`;
- kiểm tra các file ảnh có tồn tại;
- kiểm tra model forward/backward;
- kiểm tra quyền ghi thư mục output.
