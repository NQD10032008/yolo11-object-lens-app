import time
from pathlib import Path
import numpy as np
from ultralytics import YOLO


class ObjectDetector:
    def __init__(self, weights_path: str = "yolo11n.pt"):
        self.weights_path = weights_path
        self.model = YOLO(weights_path)

    def predict(
        self,
        image_bgr: np.ndarray,
        conf: float = 0.30,
        iou: float = 0.45,
    ) -> tuple[list[dict], float]:
        if image_bgr is None or image_bgr.size == 0:
            return [], 0.0

        t0 = time.perf_counter()
        results = self.model.predict(
            source=image_bgr,
            conf=float(conf),
            iou=float(iou),
            verbose=False,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if not results:
            return [], elapsed_ms

        result = results[0]
        names = result.names or {}
        detections: list[dict] = []

        if result.boxes is None or len(result.boxes) == 0:
            return detections, elapsed_ms

        h, w = image_bgr.shape[:2]
        for idx, box in enumerate(result.boxes, start=1):
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            x1 = max(0, min(x1, w - 1))
            y1 = max(0, min(y1, h - 1))
            x2 = max(0, min(x2, w - 1))
            y2 = max(0, min(y2, h - 1))

            conf_val = float(box.conf[0])
            cls_id = int(box.cls[0])
            label = str(names.get(cls_id, f"class_{cls_id}"))

            detections.append({
                "id": idx,
                "label": label,
                "confidence": conf_val,
                "bbox": (x1, y1, x2, y2),
            })

        detections.sort(key=lambda item: item["confidence"], reverse=True)
        return detections, elapsed_ms
