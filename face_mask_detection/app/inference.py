"""OpenCV + TensorFlow SavedModel / Keras inference utilities."""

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
from src.metrics import decode_predictions

# BGR colors for OpenCV overlays
CV_COLORS = {
    "with_mask": (40, 200, 40),
    "without_mask": (40, 40, 220),
    "mask_weared_incorrect": (0, 180, 255),
}


class MaskDetectorInference:
    """Load a SavedModel or .keras checkpoint and run detection on BGR frames."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        conf_threshold: float = config.CONF_THRESHOLD,
    ):
        self.conf_threshold = conf_threshold
        self.model = self._load(model_path)
        self.image_size = config.IMAGE_SIZE

    def _load(self, model_path: str | Path | None):
        candidates = []
        if model_path:
            candidates.append(Path(model_path))
        candidates.extend(
            [
                config.MODELS_DIR / "saved_model",
                config.MODELS_DIR / "mask_detector_final.keras",
                config.MODELS_DIR / "best_mask_detector.keras",
            ]
        )
        for path in candidates:
            if not path.exists():
                continue
            print(f"Loading inference model from {path}")
            if path.is_dir():
                return tf.saved_model.load(str(path))
            return tf.keras.models.load_model(str(path), compile=False)
        raise FileNotFoundError(
            "No trained model found under outputs/models. Train first."
        )

    def _predict_arrays(self, x: np.ndarray):
        if hasattr(self.model, "signatures"):
            # SavedModel
            fn = self.model.signatures.get("serving_default")
            if fn is None:
                # raw callable
                out = self.model(tf.constant(x), training=False)
            else:
                out = fn(tf.constant(x))
        else:
            out = self.model(x, training=False)

        if isinstance(out, dict):
            # Keys may be 'boxes'/'labels' or 'output_0'/...
            boxes_key = "boxes" if "boxes" in out else sorted(out.keys())[0]
            labels_key = "labels" if "labels" in out else sorted(out.keys())[1]
            boxes = out[boxes_key].numpy()[0]
            labels = out[labels_key].numpy()[0]
        else:
            boxes = np.array(out[0])[0]
            labels = np.array(out[1])[0]
        return boxes, labels

    def preprocess(self, bgr: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.image_size, self.image_size))
        x = resized.astype(np.float32)
        x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
        x = np.expand_dims(x, 0)
        return x, (w, h)

    def detect(self, bgr: np.ndarray) -> list[dict]:
        x, (w, h) = self.preprocess(bgr)
        boxes, labels = self._predict_arrays(x)
        decoded = decode_predictions(boxes, labels, self.conf_threshold)
        results = []
        for box, cls_id, score in decoded:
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
