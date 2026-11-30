# dataset.py

## 1. Dataset

Project sử dụng bộ NIH ChestX-ray14. File metadata chính là `Data_Entry_2017_v2020.csv`, còn ảnh được lưu trong thư mục `images/`.

Mỗi dòng trong CSV mô tả một ảnh X-quang và chứa các trường như:

- `Image Index`.
- `Finding Labels`.
- `Patient Age`.
- `Patient Sex`.
- `View Position`.
- thông tin kích thước và khoảng cách pixel.

## 2. Cách chia dữ liệu

Project sử dụng hai file danh sách ảnh:

- `train_val_list.txt`: danh sách ảnh dùng cho huấn luyện và validation.
- `test_list.txt`: danh sách ảnh dùng cho kiểm thử.

Trong quá trình huấn luyện, tập train_val được chia ngẫu nhiên theo seed:

- phần lớn dùng để training;
- `val_split` mặc định bằng `10%`;
- seed mặc định là `42`.

Trong log huấn luyện ban đầu, tập dữ liệu gồm:

- 77.860 ảnh train.
- 8.651 ảnh validation.
- 25.595 ảnh test.

## 3. Lọc dữ liệu

Dataset giữ lại các dòng thuộc split (`train_val_list.txt` hoặc `test_list.txt`) và bỏ qua các dòng không hợp lệ theo các điều kiện sau:

- tuổi nhỏ hơn `min_age`;
- tuổi lớn hơn `max_age`;
- thiếu `Patient Age`;
- thiếu `Patient Sex`;
- thiếu `View Position`.

Giá trị mặc định:

- `min_age = 1`.
- `max_age = 100`.

Lưu ý: `__init__` không kiểm tra trước sự tồn tại của file ảnh trên đĩa; nếu ảnh không tồn tại trong thư mục dữ liệu, `FileNotFoundError` sẽ được ném ra khi đọc mẫu trong `__getitem__`.

## 4. Tiền xử lý ảnh

Ảnh được đọc ở chế độ grayscale (`.convert("L")`):

```text
PIL Image (Grayscale) -> [Augmentation nếu train] -> Resize 224x224 -> ToTensor -> Normalize
```

Giá trị normalize gần đúng thống kê grayscale của ChestX-ray14:

- mean: `0.5006`.
- standard deviation: `0.2520`.

Mặc dù các hàm transform và tham số CLI có tùy chọn `grayscale`/`--rgb`, `ChestXrayAgeDataset.__getitem__` hiện luôn chuyển ảnh sang chế độ grayscale 1 kênh (`.convert("L")`), do đó mô hình và pipeline thực tế chỉ dùng ảnh grayscale.

## 5. Augmentation

Có ba chiến lược augmentation:

### `none`

- grayscale;
- resize;
- normalize.

### `standard`

- horizontal flip;
- rotate tối đa 5 độ;
- brightness và contrast jitter nhỏ.

### `strong`

- horizontal flip;
- rotate tối đa 10 độ;
- affine translation và scale;
- brightness và contrast jitter lớn.

Augmentation chỉ áp dụng cho tập train. Validation và test chỉ dùng pipeline resize và normalize.

## 6. Mã hóa giới tính

- `M` được ánh xạ thành `0`.
- `F` được ánh xạ thành `1`.

Giá trị không hợp lệ được đặt về `0`.

## 7. Mã hóa tư thế chụp

- `PA` được ánh xạ thành `0`.
- `AP` được ánh xạ thành `1`.

Giá trị không hợp lệ được đặt về `0`.

## 8. Mã hóa Finding Labels

Finding Labels là chuỗi phân cách bằng dấu `|`. Project chuyển thành vector multi-hot cố định gồm 14 nhãn theo thứ tự:

1. Atelectasis
2. Cardiomegaly
3. Consolidation
4. Edema
5. Effusion
6. Emphysema
7. Fibrosis
8. Hernia
9. Infiltration
10. Mass
11. Nodule
12. Pleural_Thickening
13. Pneumonia
14. Pneumothorax

Mỗi vị trí bằng `1` nếu bệnh có trong Finding Labels và bằng `0` nếu không có.

## 9. Vector metadata

Vector metadata đầu vào mô hình có 16 chiều:

```text
[sex, view_position, 14 finding labels]
```

Ví dụ:

- phần tử 0: giới tính;
- phần tử 1: tư thế chụp;
- phần tử 2–15: 14 nhãn bệnh.
