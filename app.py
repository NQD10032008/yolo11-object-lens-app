from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
import streamlit as st

from detector import ObjectDetector
from utils import (
    build_detail_table,
    build_summary_table,
    crop_detection_rgb,
    draw_objects,
    extract_ocr_text,
)

st.set_page_config(
    page_title="LensAI — Nhận diện vật thể & Đọc chữ YOLO11",
    page_icon="🔍",
    layout="wide",
)

st.markdown(
    """
    <style>
        .main-header {
            background: linear-gradient(135deg, #0f172a 0%, #1d4ed8 100%);
            padding: 1.2rem 1.4rem;
            border-radius: 14px;
            color: #ffffff;
            margin-bottom: 0.5rem;
        }
        .main-header h1 {
            margin: 0;
            font-size: 1.65rem;
            font-weight: 700;
        }
        .main-header p {
            margin: 0.35rem 0 0 0;
            color: #dbeafe;
            font-size: 0.95rem;
        }
        .tag-pill {
            display: inline-block;
            background: #eff6ff;
            color: #1e40af;
            border: 1px solid #bfdbfe;
            padding: 0.25rem 0.65rem;
            border-radius: 999px;
            font-size: 0.85rem;
            font-weight: 600;
            margin: 0.2rem 0.25rem 0.2rem 0;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_guide_content() -> None:
    st.markdown(
        """
        **1. Chọn nguồn ảnh đầu vào**
        * Ở thanh bên trái, chọn **Tải ảnh lên từ máy**, **Chụp ảnh trực tiếp** bằng camera, hoặc **Ảnh mẫu trong thư mục**.

        **2. Nhận diện, soi cắt vật thể & đọc chữ**
        * Điều chỉnh **Confidence** và **IoU**, lọc theo **tên vật thể** nếu cần.
        * Mở mục **Cắt từng vật thể** để xem riêng từng món phát hiện được.
        * Mở mục **Đọc chữ (OCR)** để trích xuất chữ trên toàn ảnh hoặc trên một vật thể/vùng đã chọn.

        **3. Tải kết quả**
        * Tải ảnh đã gắn khung **(.PNG)** hoặc bảng thống kê **(.CSV)**.
        """
    )


if hasattr(st, "dialog"):
    @st.dialog("Hướng dẫn cách dùng")
    def show_guide_dialog() -> None:
        render_guide_content()
        if st.button("Đóng", type="primary"):
            st.rerun()

title_col, btn_col = st.columns([5, 1], vertical_alignment="center")
with title_col:
    st.markdown(
        """
        <div class="main-header">
            <h1>LensAI — Phát hiện Vật thể, Cắt vùng & Đọc chữ (YOLO11)</h1>
            <p>Tải ảnh lên, chụp ảnh trực tiếp hoặc chọn ảnh mẫu để gọi tên vật thể, cắt từng vùng và trích xuất chữ.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with btn_col:
    if hasattr(st, "dialog"):
        if st.button("Cách dùng", width="stretch", type="secondary"):
            show_guide_dialog()
    else:
        with st.expander("Cách dùng", expanded=False):
            render_guide_content()

MODEL_FILE = "yolo11n.pt"
SAMPLE_DIR = Path("sample_images")


@st.cache_resource(show_spinner="Đang khởi tạo mô hình YOLO11...")
def get_detector(weights_path: str) -> ObjectDetector:
    return ObjectDetector(weights_path=weights_path)


try:
    detector = get_detector(MODEL_FILE)
except Exception as exc:
    st.error(f"Không thể khởi tạo mô hình `{MODEL_FILE}`: {exc}")
    st.stop()

with st.sidebar:
    st.header("Điều khiển")
    source_mode = st.radio(
        "Chọn nguồn ảnh",
        ["Tải ảnh lên từ máy", "Chụp ảnh trực tiếp", "Ảnh mẫu trong thư mục"],
    )
    conf_val = st.slider(
        "Ngưỡng tin cậy (Confidence)",
        min_value=0.10,
        max_value=0.95,
        value=0.30,
        step=0.05,
    )
    iou_val = st.slider(
        "Ngưỡng chồng lặp khung (IoU)",
        min_value=0.10,
        max_value=0.90,
        value=0.45,
        step=0.05,
    )

pil_image = None
image_caption = ""

if source_mode == "Tải ảnh lên từ máy":
    uploaded_file = st.file_uploader(
        "Chọn file ảnh (JPG, PNG, WEBP, BMP)",
        type=["jpg", "jpeg", "png", "webp", "bmp"],
    )
    if uploaded_file is not None:
        try:
            opened = Image.open(uploaded_file)
            opened = ImageOps.exif_transpose(opened)
            pil_image = opened.convert("RGB")
            image_caption = uploaded_file.name
        except (UnidentifiedImageError, OSError):
            st.error("File tải lên không phải ảnh hợp lệ hoặc bị lỗi định dạng.")

elif source_mode == "Chụp ảnh trực tiếp":
    captured_photo = st.camera_input("Bấm nút chụp ảnh trực tiếp")
    if captured_photo is not None:
        try:
            opened = Image.open(captured_photo)
            opened = ImageOps.exif_transpose(opened)
            pil_image = opened.convert("RGB")
            image_caption = "Ảnh chụp trực tiếp"
        except (UnidentifiedImageError, OSError):
            st.error("Không đọc được ảnh từ camera. Hãy thử chụp lại.")

else:
    sample_files = (
        sorted([
            p for p in SAMPLE_DIR.iterdir()
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
        ])
        if SAMPLE_DIR.exists()
        else []
    )
    if not sample_files:
        st.info("Chưa có ảnh nào trong `sample_images/`. Hãy chuyển sang **Tải ảnh lên từ máy** hoặc **Chụp ảnh trực tiếp**.")
    else:
        chosen = st.selectbox("Chọn ảnh mẫu", [p.name for p in sample_files])
        try:
            opened = Image.open(SAMPLE_DIR / chosen)
            opened = ImageOps.exif_transpose(opened)
            pil_image = opened.convert("RGB")
            image_caption = chosen
        except (UnidentifiedImageError, OSError):
            st.error(f"Không đọc được ảnh mẫu `{chosen}`.")

if pil_image is None:
    st.info("Hãy tải một bức ảnh lên, chụp ảnh trực tiếp hoặc chọn ảnh mẫu ở thanh bên trái để bắt đầu.")
    st.stop()

rgb_img = np.array(pil_image)
bgr_img = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)

try:
    all_detections, elapsed_ms = detector.predict(bgr_img, conf=conf_val, iou=iou_val)
except Exception as exc:
    st.error(f"Xảy ra lỗi khi nhận diện ảnh: {exc}")
    st.stop()

available_labels = sorted({d["label"] for d in all_detections})
selected_labels = st.multiselect(
    "Lọc theo tên vật thể (bỏ trống để hiển thị tất cả)",
    options=available_labels,
    default=[],
)

filtered_detections = (
    [d for d in all_detections if d["label"] in selected_labels]
    if selected_labels
    else all_detections
)

annotated_bgr = draw_objects(bgr_img, filtered_detections)
annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

m1, m2, m3 = st.columns(3)
m1.metric("Số vật thể phát hiện", len(filtered_detections))
m2.metric("Số loại vật thể", len({d["label"] for d in filtered_detections}))
m3.metric("Tốc độ xử lý", f"{elapsed_ms:.1f} ms")

if filtered_detections:
    st.markdown("**Các vật thể nhận diện được:**")
    pills_html = "".join(
        f'<span class="tag-pill">#{d["id"]} {d["label"]} • {d["confidence"] * 100:.1f}%</span>'
        for d in filtered_detections
    )
    st.markdown(pills_html, unsafe_allow_html=True)
else:
    st.warning("Không phát hiện vật thể nào với ngưỡng hiện tại. Thử giảm **Ngưỡng tin cậy (Confidence)** xuống 0.15 - 0.25.")

st.write("")
col_left, col_right = st.columns(2, gap="medium")
with col_left:
    st.subheader("Ảnh gốc")
    st.image(rgb_img, caption=image_caption, width="stretch")

with col_right:
    st.subheader("Ảnh đã gắn tên vật thể")
    st.image(annotated_rgb, caption="Kết quả phát hiện", width="stretch")

if filtered_detections:
    with st.expander("Cắt từng vật thể phát hiện được (kiểu soi vùng Google Lens)"):
        crop_cols = st.columns(min(4, len(filtered_detections)))
        for idx, item in enumerate(filtered_detections):
            cropped_rgb = crop_detection_rgb(rgb_img, item["bbox"])
            with crop_cols[idx % len(crop_cols)]:
                st.image(
                    cropped_rgb,
                    caption=f"#{item['id']} {item['label']} ({item['confidence']*100:.1f}%)",
                    width="stretch",
                )

with st.expander("Đọc chữ từ ảnh / vùng vật thể (OCR)"):
    ocr_scope = st.radio(
        "Phạm vi đọc chữ",
        ["Toàn bộ ảnh hiện tại", "Một vật thể đã phát hiện"],
        horizontal=True,
    )
    target_rgb = rgb_img
    if ocr_scope == "Một vật thể đã phát hiện" and filtered_detections:
        choice_map = {
            f"#{d['id']} - {d['label']} ({d['confidence']*100:.1f}%)": d
            for d in filtered_detections
        }
        chosen_det_key = st.selectbox("Chọn vùng vật thể để đọc chữ", list(choice_map.keys()))
        target_rgb = crop_detection_rgb(rgb_img, choice_map[chosen_det_key]["bbox"], pad=12)
    elif ocr_scope == "Một vật thể đã phát hiện" and not filtered_detections:
        st.info("Chưa có vật thể nào để cắt; hệ thống sẽ đọc chữ trên toàn bộ ảnh.")

    if st.button("Trích xuất chữ (OCR)", type="primary"):
        ocr_text, ocr_err = extract_ocr_text(target_rgb)
        if ocr_err:
            st.warning(ocr_err)
        elif ocr_text:
            st.text_area("Nội dung chữ trích xuất được", value=ocr_text, height=160)
        else:
            st.info("Không tìm thấy chữ rõ ràng trong vùng ảnh này.")

st.subheader("Tổng hợp theo tên vật thể")
st.dataframe(build_summary_table(filtered_detections), width="stretch", hide_index=True)

with st.expander("Xem danh sách chi tiết từng vật thể"):
    detail_df = build_detail_table(filtered_detections)
    st.dataframe(detail_df, width="stretch", hide_index=True)
    if not detail_df.empty:
        st.download_button(
            label="Tải bảng kết quả (.CSV)",
            data=detail_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="ket_qua_vat_the.csv",
            mime="text/csv",
        )

ok, png_bytes = cv2.imencode(".png", annotated_bgr)
if ok:
    st.download_button(
        label="Tải ảnh kết quả (.PNG)",
        data=png_bytes.tobytes(),
        file_name="anh_ket_qua_vat_the.png",
        mime="image/png",
    )