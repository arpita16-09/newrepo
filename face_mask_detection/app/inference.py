"""OpenCV + TensorFlow SavedModel inference (YuNet faces + mask CNN)."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config
from src.evaluate import detect_full_image, load_trained_model
from src.face_detector import YuNetFaceDetector

CV_COLORS = {
    "with_mask": (40, 200, 40),
    "without_mask": (40, 40, 220),
    "mask_weared_incorrect": (0, 180, 255),
}


class MaskDetectorInference:
    """Full-image mask detection: YuNet face proposals + MobileNetV2 classifier."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        conf_threshold: float = config.CONF_THRESHOLD,
    ):
        self.conf_threshold = conf_threshold
        self.model = load_trained_model(model_path)
        self.face_det = YuNetFaceDetector()

    def detect(self, bgr: np.ndarray) -> list[dict]:
        h, w = bgr.shape[:2]
        raw = detect_full_image(self.model, self.face_det, bgr, self.conf_threshold)
        results = []
        for box, cls_id, score in raw:
            ymin, xmin, ymax, xmax = box
            results.append(
                {
                    "box_norm": box,
                    "box_xyxy": (
                        int(xmin * w),
                        int(ymin * h),
                        int(xmax * w),
                        int(ymax * h),
                    ),
                    "class_id": int(cls_id),
                    "class_name": config.IDX_TO_CLASS[int(cls_id)],
                    "score": float(score),
                }
            )
        return results

    def annotate(self, bgr: np.ndarray, detections: list[dict] | None = None) -> np.ndarray:
        if detections is None:
            detections = self.detect(bgr)
        out = bgr.copy()
        for det in detections:
            x1, y1, x2, y2 = det["box_xyxy"]
            color = CV_COLORS.get(det["class_name"], (200, 200, 200))
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
            label = f"{det['class_name']} {det['score']:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(out, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, y1), color, -1)
            cv2.putText(
                out,
                label,
                (x1 + 2, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 0),
                1,
                cv2.LINE_AA,
            )
        return out
