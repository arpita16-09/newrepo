"""OpenCV YuNet face detector for proposal generation at inference time."""

from __future__ import annotations

import urllib.request
from pathlib import Path

import cv2
import numpy as np

from . import config


def ensure_yunet_weights(path: Path | None = None) -> Path:
    path = Path(path or config.YUNET_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 1000:
        return path
    print(f"Downloading YuNet ONNX → {path}")
    urllib.request.urlretrieve(config.YUNET_URL, path)
    return path


class YuNetFaceDetector:
    """Thin wrapper around OpenCV FaceDetectorYN."""

    def __init__(
        self,
        model_path: Path | str | None = None,
        score_threshold: float = config.YUNET_SCORE_THRESHOLD,
        nms_threshold: float = config.YUNET_NMS_THRESHOLD,
    ):
        model_path = ensure_yunet_weights(Path(model_path) if model_path else None)
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self._model_path = str(model_path)
        self._detector = None
        self._size = None

    def _get(self, width: int, height: int):
        size = (width, height)
        if self._detector is None or self._size != size:
            self._detector = cv2.FaceDetectorYN.create(
                self._model_path,
                "",
                size,
                self.score_threshold,
                self.nms_threshold,
                5000,
            )
            self._size = size
        return self._detector

    def detect(self, bgr: np.ndarray) -> list[tuple[np.ndarray, float]]:
        """Return list of (box_norm yxyx, score)."""
        h, w = bgr.shape[:2]
        det = self._get(w, h)
        # OpenCV ≥4.5.4 API
        _, faces = det.detect(bgr)
        results = []
        if faces is None:
            return results
        for face in faces:
            x, y, bw, bh = face[:4]
            score = float(face[-1])
            xmin = max(0.0, x / w)
            ymin = max(0.0, y / h)
            xmax = min(1.0, (x + bw) / w)
            ymax = min(1.0, (y + bh) / h)
            if xmax <= xmin or ymax <= ymin:
                continue
            results.append(
                (np.array([ymin, xmin, ymax, xmax], dtype=np.float32), score)
            )
        return results
