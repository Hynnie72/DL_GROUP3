from __future__ import annotations

import io
import math
import sys
import time
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image
from torchvision import transforms

# ---------------------------------------------------------------------
# Paths and imports: keep the group's original src/ unchanged.
# Expected layout:
# project_root/
#   app.py
#   src/model.py
#   trained_model/experiment/best_model.pth
# ---------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from src.model import MetadataAwareEfficientNetV2  # noqa: E402

IMAGE_SIZE = 224
IMG_MEAN = (0.5006,)
IMG_STD = (0.2520,)

FINDING_LABELS = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Effusion",
    "Emphysema",
    "Fibrosis",
    "Hernia",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pleural_Thickening",
    "Pneumonia",
    "Pneumothorax",
]

DEFAULT_CHECKPOINT = PROJECT_ROOT / "trained_model" / "experiment" / "best_model.pth"
LOG_DIR = PROJECT_ROOT / "artifact" / "local_web_tensorboard"

st.set_page_config(
    page_title="Chest X-ray Age Regression",
    page_icon="🩻",
    layout="wide",
)

st.title("🩻 Dự đoán tuổi từ ảnh X-quang ngực")
st.caption(
    "Ứng dụng kiểm thử cục bộ cho MetadataAwareEfficientNetV2. "
    "Ảnh và dữ liệu nhập được xử lý trên máy đang chạy ứng dụng."
)

# ----------------------------- Helpers ------------------------------

def encode_metadata(sex: str, view: str, findings: list[str]) -> torch.Tensor:
    """Match dataset.py: [sex, view, 14 disease multi-hot] = 16 values."""
    sex_value = 0.0 if sex == "Nam (M)" else 1.0
    view_value = 0.0 if view == "PA" else 1.0
    selected = set(findings)
    disease_values = [1.0 if name in selected else 0.0 for name in FINDING_LABELS]
    vector = [sex_value, view_value] + disease_values
    return torch.tensor(vector, dtype=torch.float32).unsqueeze(0)


def image_to_tensor(image: Image.Image) -> torch.Tensor:
    """Match dataset.py validation preprocessing."""
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMG_MEAN, std=IMG_STD),
    ])
    return transform(image.convert("RGB")).unsqueeze(0)


def regression_metrics(y_true: list[float], y_pred: list[float]) -> dict[str, float]:
    true = np.asarray(y_true, dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.float64)
    errors = pred - true
    mae = float(np.mean(np.abs(errors)))
    mse = float(np.mean(errors ** 2))
    rmse = float(math.sqrt(mse))
    ss_res = float(np.sum(errors ** 2))
    ss_tot = float(np.sum((true - np.mean(true)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else float("nan")
    return {"MAE": mae, "MSE": mse, "RMSE": rmse, "R²": r2}


@st.cache_resource(show_spinner="Đang nạp mô hình và checkpoint...")
def load_model(checkpoint_path: str, checkpoint_mtime: float, device_name: str):
    device = torch.device(device_name)
    # metadata_dim=16 is required by the group's dataset.py and checkpoint.
    model = MetadataAwareEfficientNetV2(
        metadata_dim=16,
        pretrained=False,  # never download ImageNet weights; checkpoint supplies trained weights
        in_channels=1,
        meta_embedding_dim=128,
        fusion_dim=256,
        head_dropout=0.3,
    )
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    if "model_state_dict" not in checkpoint:
        raise KeyError("Checkpoint không có khóa 'model_state_dict'.")
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device)
    model.eval()
    return model, checkpoint, device


def predict_one(model, device, image_tensor, metadata_tensor):
    image_tensor = image_tensor.to(device)
    metadata_tensor = metadata_tensor.to(device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        output = model(image_tensor, metadata_tensor)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    predicted_age = float(output.reshape(-1)[0].detach().cpu().item())
    return predicted_age, elapsed_ms


def log_tensorboard(records: pd.DataFrame):
    """Log aggregate regression metrics; only rows with a known true age are used."""
    try:
        from torch.utils.tensorboard import SummaryWriter
    except Exception:
        return False, "Chưa cài TensorBoard. Cài bằng: pip install tensorboard"

    valid = records.dropna(subset=["Tuổi thực tế", "Tuổi dự đoán"])
    if valid.empty:
        return False, "Chưa có mẫu nào có tuổi thực tế để ghi chỉ số."
    metrics = regression_metrics(
        valid["Tuổi thực tế"].astype(float).tolist(),
        valid["Tuổi dự đoán"].astype(float).tolist(),
    )
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(LOG_DIR))
    step = len(valid)
    for name, value in metrics.items():
        if np.isfinite(value):
            writer.add_scalar(f"evaluation/{name}", value, step)
    writer.add_scalar("inference/mean_latency_ms", float(valid["Thời gian (ms)"].mean()), step)
    writer.flush()
    writer.close()
    return True, f"Đã ghi metrics với {step} mẫu vào {LOG_DIR}"


# ------------------------------ Sidebar -----------------------------

with st.sidebar:
    st.header("Cấu hình")
    default_path = str(DEFAULT_CHECKPOINT) if DEFAULT_CHECKPOINT.exists() else ""
    checkpoint_path_text = st.text_input(
        "Đường dẫn checkpoint (.pth)",
        value=default_path,
        help="Mặc định: trained_model/experiment/best_model.pth",
    )
    use_cuda = torch.cuda.is_available()
    device_name = "cuda" if use_cuda else "cpu"
    st.write(f"Thiết bị: **{device_name.upper()}**")
    if use_cuda:
        st.caption(torch.cuda.get_device_name(0))
    else:
        st.warning("Không phát hiện CUDA. Ứng dụng sẽ chạy bằng CPU.")

    st.divider()
    st.caption("Thông số tiền xử lý lấy theo dataset.py của nhóm: grayscale, 224×224, mean=0.5006, std=0.2520.")

# ------------------------------ Load model ---------------------------

model = None
checkpoint = None
device = torch.device(device_name)
checkpoint_path = Path(checkpoint_path_text).expanduser() if checkpoint_path_text else None

if checkpoint_path and checkpoint_path.is_file():
    try:
        model, checkpoint, device = load_model(
            str(checkpoint_path.resolve()),
            checkpoint_path.stat().st_mtime,
            device_name,
        )
        st.success(
            f"Đã nạp checkpoint thành công — epoch {checkpoint.get('epoch', 'không rõ')}, "
            f"best MAE: {checkpoint.get('best_mae', float('nan')):.4f}"
        )
    except Exception as exc:
        st.error(f"Không nạp được checkpoint: {exc}")
        st.stop()
else:
    st.warning("Chưa tìm thấy checkpoint. Hãy đặt best_model.pth đúng vị trí hoặc nhập đường dẫn ở thanh bên.")
    st.stop()

# ------------------------------ Input form ---------------------------

left, right = st.columns([1.05, 1])

with left:
    st.subheader("1. Dữ liệu đầu vào")
    uploaded_image = st.file_uploader(
        "Tải ảnh X-quang ngực",
        type=["png", "jpg", "jpeg", "bmp"],
        help="Chọn một ảnh X-quang. Ảnh sẽ được chuyển grayscale và resize 224×224.",
    )
    if uploaded_image is not None:
        try:
            pil_image = Image.open(uploaded_image).convert("RGB")
            st.image(pil_image, caption="Ảnh đã tải lên", use_container_width=True)
        except Exception as exc:
            st.error(f"Không đọc được ảnh: {exc}")
            pil_image = None
    else:
        pil_image = None

with right:
    st.subheader("2. Metadata bệnh nhân")
    sex = st.selectbox("Giới tính", ["Nam (M)", "Nữ (F)"])
    view = st.selectbox("Tư thế chụp", ["PA", "AP"])
    selected_findings = st.multiselect(
        "Nhãn bệnh lý (Finding Labels)",
        FINDING_LABELS,
        help="Chọn các nhãn có trong hồ sơ. Nếu không có nhãn nào, để trống (tương đương vector toàn số 0).",
    )
    true_age = st.number_input(
        "Tuổi thực tế (nếu đã biết, dùng để đánh giá)",
        min_value=1.0,
        max_value=100.0,
        value=50.0,
        step=1.0,
        help="Để trống ô xác nhận bên dưới nếu chỉ muốn dự đoán mà không có nhãn thật.",
    )
    has_true_age = st.checkbox("Tôi có tuổi thực tế và muốn tính sai số", value=False)

if st.button("🔍 Dự đoán tuổi", type="primary", use_container_width=True):
    if pil_image is None:
        st.error("Hãy tải ảnh X-quang trước.")
    else:
        try:
            image_tensor = image_to_tensor(pil_image)
            metadata_tensor = encode_metadata(sex, view, selected_findings)
            predicted_age, latency_ms = predict_one(model, device, image_tensor, metadata_tensor)
            actual_age = float(true_age) if has_true_age else np.nan

            row = {
                "Thời điểm": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "Tên ảnh": uploaded_image.name if uploaded_image else "image",
                "Tuổi thực tế": actual_age,
                "Tuổi dự đoán": predicted_age,
                "Sai số tuyệt đối": abs(predicted_age - actual_age) if has_true_age else np.nan,
                "Thời gian (ms)": latency_ms,
                "Giới tính": sex,
                "Tư thế": view,
                "Nhãn bệnh lý": " | ".join(selected_findings) if selected_findings else "No Finding / không chọn",
            }
            st.session_state.setdefault("prediction_records", []).append(row)
            st.session_state["latest_prediction"] = row
        except Exception as exc:
            st.exception(exc)

# ------------------------------ Results ------------------------------

latest = st.session_state.get("latest_prediction")
if latest:
    st.divider()
    st.subheader("3. Kết quả dự đoán gần nhất")
    m1, m2, m3 = st.columns(3)
    m1.metric("Tuổi dự đoán", f"{latest['Tuổi dự đoán']:.2f} tuổi")
    m2.metric("Thời gian suy luận", f"{latest['Thời gian (ms)']:.2f} ms")
    m3.metric(
        "Sai số tuyệt đối",
        f"{latest['Sai số tuyệt đối']:.2f} tuổi"
        if pd.notna(latest["Sai số tuyệt đối"]) else "Chưa có nhãn thật",
    )

records = pd.DataFrame(st.session_state.get("prediction_records", []))
if not records.empty:
    st.divider()
    st.subheader("4. Lịch sử kiểm thử")
    st.dataframe(records, use_container_width=True, hide_index=True)

    valid = records.dropna(subset=["Tuổi thực tế", "Tuổi dự đoán"])
    if not valid.empty:
        metrics = regression_metrics(
            valid["Tuổi thực tế"].astype(float).tolist(),
            valid["Tuổi dự đoán"].astype(float).tolist(),
        )
        st.subheader(f"5. Chỉ số hồi quy trên {len(valid)} mẫu có tuổi thực tế")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("MAE", f"{metrics['MAE']:.4f}")
        c2.metric("MSE", f"{metrics['MSE']:.4f}")
        c3.metric("RMSE", f"{metrics['RMSE']:.4f}")
        c4.metric("R²", f"{metrics['R²']:.4f}" if np.isfinite(metrics["R²"]) else "Không xác định")

        st.caption(
            "Các chỉ số được tính trên những ảnh đã kiểm thử trong phiên hiện tại có nhập tuổi thực tế. "
            "Một ảnh đơn lẻ không đủ để đánh giá độ tổng quát của mô hình."
        )
        if st.button("Ghi các chỉ số hiện tại vào TensorBoard"):
            ok, message = log_tensorboard(records)
            if ok:
                st.success(message)
            else:
                st.warning(message)
    else:
        st.info("Nhập tuổi thực tế cho một hoặc nhiều mẫu để tính MAE, MSE, RMSE và R².")

    csv_data = records.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "Tải lịch sử kiểm thử (CSV)",
        data=csv_data,
        file_name="local_web_test_results.csv",
        mime="text/csv",
    )
    if st.button("Xóa lịch sử kiểm thử"):
        st.session_state["prediction_records"] = []
        st.session_state.pop("latest_prediction", None)
        st.rerun()

st.divider()
st.caption(
    "Lưu ý: ứng dụng phục vụ kiểm thử học tập, không phải công cụ chẩn đoán y khoa. "
    "Kết quả phụ thuộc vào chất lượng ảnh và metadata nhập vào."
)
