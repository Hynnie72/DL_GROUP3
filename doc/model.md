# model.py

## 1. Tổng quan

Mô hình `MetadataAwareEfficientNetV2` dự đoán tuổi bệnh nhân bằng cách kết hợp hai nguồn dữ liệu:

- ảnh X-quang ngực;
- metadata gồm giới tính, tư thế chụp và nhãn bệnh.

```mermaid
flowchart LR
    A[Ảnh X-quang 1x224x224] --> B[Stem]
    B --> C[EfficientNetV2-S Early Stages]
    C --> P[Early Pool 64 chiều]
    D[Metadata 16 chiều] --> E[Metadata Extractor]
    P --> F[Gating Fusion]
    E --> F
    C --> G[Late Stages]
    G --> H[Late Image Features]
    F --> I[Concatenate]
    H --> I
    I --> J[Regression Head]
    J --> K[Tuổi dự đoán]
```

## 2. Backbone EfficientNetV2-S

Backbone được tạo bằng thư viện `timm` với tên:

```text
tf_efficientnetv2_s
```

Model mặc định sử dụng grayscale với một kênh đầu vào. Các trọng số pretrained có thể được bật hoặc tắt bằng `--pretrained` hoặc `--no_pretrained`.

Backbone được chia thành hai phần:

- early stages: stem và các block 0–2;
- late stages: các block 3–5 và conv head.

Đặc trưng early có 64 kênh sau adaptive average pooling.

## 3. Metadata extractor

Metadata extractor là mạng MLP hai lớp:

```text
16 chiều
-> Linear
-> BatchNorm
-> ReLU
-> Dropout
-> Linear
-> BatchNorm
-> ReLU
-> 128 chiều
```

Embedding metadata mặc định có chiều `128`.

## 4. Gating fusion

Gating fusion nhận hai vector:

- đặc trưng ảnh early: `64` chiều;
- embedding metadata: `128` chiều.

Metadata được dùng để tạo gate có kích thước `64`, sau đó nhân với đặc trưng ảnh theo từng kênh:

```text
gate = sigmoid(Linear(metadata))
gated_image = image_features * gate
fused = [gated_image, metadata_embedding]
```

Vector fused được đưa qua MLP thành embedding có chiều `256`.

## 5. Late stages

Ảnh sau khi đi qua early stages tiếp tục đi qua các late stages của backbone. Sau adaptive average pooling, đặc trưng ảnh trễ có chiều `1280`.

## 6. Regression head

Vector cuối cùng là concatenation:

```text
1280 chiều late image features
+ 256 chiều fused features
= 1536 chiều
```

Regression head gồm:

- Dropout;
- Linear `1536 -> 256`;
- ReLU;
- Dropout;
- Linear `256 -> 1`.

Mô hình không dùng activation sau output cuối nên output là tuổi liên tục.

## 7. Số tham số

Kết quả huấn luyện ghi nhận mô hình có:

- 20.666.977 tham số trainable;
- 20.666.977 tổng tham số trainable trong checkpoint thực nghiệm.
