from collections import defaultdict
import cv2
import numpy as np
import pandas as pd
from PIL import Image


def _color_for_label(label: str) -> tuple[int, int, int]:
    palette = [
        (37, 99, 235),    # xanh dương
        (22, 163, 74),    # xanh lá
        (234, 88, 12),    # cam
        (147, 51, 234),   # tím
        (202, 138, 4),    # vàng đậm
        (220, 38, 38),    # đỏ
        (13, 148, 136),   # ngọc
    ]
    digest = sum((i + 1) * ord(ch) for i, ch in enumerate(label))
    return palette[digest % len(palette)]


def draw_objects(image_bgr: np.ndarray, detections: list[dict]) -> np.ndarray:
    annotated = image_bgr.copy()
    if not detections:
        return annotated

    h, w = annotated.shape[:2]
    thickness = max(2, round(min(h, w) / 350))
    font_scale = max(0.5, min(1.0, min(h, w) / 900))

    for item in detections:
        x1, y1, x2, y2 = item["bbox"]
        label = item["label"]
        conf = item["confidence"]
        color = _color_for_label(label)

        text = f"#{item['id']} {label} ({conf * 100:.1f}%)"
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

        (tw, th), baseline = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
        )
        box_h = th + baseline + 8
        top_y = y1 - box_h if y1 - box_h >= 0 else min(y2 + 4, max(0, h - box_h))
        left_x = max(0, min(x1, max(0, w - tw - 10)))

        cv2.rectangle(
            annotated,
            (left_x, top_y),
            (min(w, left_x + tw + 10), min(h, top_y + box_h)),
            color,
            -1,
        )
        cv2.putText(
            annotated,
            text,
            (left_x + 5, min(h - 4, top_y + th + 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            max(1, thickness - 1),
            cv2.LINE_AA,
        )

    return annotated


def crop_detection_rgb(image_rgb: np.ndarray, bbox: tuple[int, int, int, int], pad: int = 8) -> np.ndarray:
    h, w = image_rgb.shape[:2]
    x1, y1, x2, y2 = bbox
    cx1 = max(0, x1 - pad)
    cy1 = max(0, y1 - pad)
    cx2 = min(w, x2 + pad)
    cy2 = min(h, y2 + pad)
    if cx2 <= cx1 or cy2 <= cy1:
        return image_rgb
    return image_rgb[cy1:cy2, cx1:cx2]


def extract_ocr_text(image_rgb: np.ndarray, lang: str = "eng+vie") -> tuple[str, str | None]:
    try:
        import pytesseract
    except ImportError:
        return "", "Chưa cài gói `pytesseract`. Chạy `pip install pytesseract` và cài Tesseract-OCR để dùng tính năng đọc chữ."

    try:
        pil_img = Image.fromarray(image_rgb)
        text = pytesseract.image_to_string(pil_img, lang=lang)
        return text.strip(), None
    except Exception:
        try:
            pil_img = Image.fromarray(image_rgb)
            text = pytesseract.image_to_string(pil_img, lang="eng")
            return text.strip(), None
        except Exception as exc:
            return "", f"Không thể chạy OCR (kiểm tra đã cài Tesseract-OCR trên máy chưa): {exc}"


def build_summary_table(detections: list[dict]) -> pd.DataFrame:
    if not detections:
        return pd.DataFrame(columns=["Tên vật thể", "Số lượng", "Độ tin cậy TB (%)"])

    grouped: dict[str, list[float]] = defaultdict(list)
    for item in detections:
        grouped[item["label"]].append(item["confidence"] * 100.0)

    rows = []
    for label, scores in sorted(grouped.items(), key=lambda kv: len(kv[1]), reverse=True):
        rows.append({
            "Tên vật thể": label,
            "Số lượng": len(scores),
            "Độ tin cậy TB (%)": round(sum(scores) / len(scores), 1),
        })

    return pd.DataFrame(rows)


def build_detail_table(detections: list[dict]) -> pd.DataFrame:
    if not detections:
        return pd.DataFrame(columns=["STT", "Tên vật thể", "Độ tin cậy (%)", "Tọa độ (x1, y1, x2, y2)"])

    rows = []
    for item in detections:
        x1, y1, x2, y2 = item["bbox"]
        rows.append({
            "STT": item["id"],
            "Tên vật thể": item["label"],
            "Độ tin cậy (%)": round(item["confidence"] * 100.0, 1),
            "Tọa độ (x1, y1, x2, y2)": f"({x1}, {y1}, {x2}, {y2})",
        })
    return pd.DataFrame(rows)