"""Evaluate classifier (P/R/F1) and full-image detector (mAP@0.5)."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config
from src.data_loader import load_splits
from src.face_detector import YuNetFaceDetector
from src.metrics import (
    classification_metrics,
    compute_detection_metrics,
    match_detections,
)
from src.model import build_mask_detector
from src.visualize import draw_boxes_tf, plot_confusion_matrix, save_prediction_figure


def load_trained_model(weights_or_keras: Path | str | None = None):
    keras_path = Path(weights_or_keras or config.MODELS_DIR / "mask_detector_final.keras")
    best_path = config.MODELS_DIR / "best_mask_detector.keras"
    for path in (keras_path, best_path):
        if path.exists():
            print(f"Loading model from {path}")
            return tf.keras.models.load_model(path, compile=False)

    weights = config.MODELS_DIR / "mask_detector.weights.h5"
    model = build_mask_detector(freeze_backbone=False)
    model(tf.zeros((1, config.IMAGE_SIZE, config.IMAGE_SIZE, 3)))
    if weights.exists():
        model.load_weights(str(weights))
        print(f"Loaded weights from {weights}")
    else:
        raise FileNotFoundError("No trained model found. Run src/train.py first.")
    return model


def classify_crop(model, crop_rgb_01: np.ndarray) -> tuple[int, float, np.ndarray]:
    """Classify a face crop; also return refined box in crop coords."""
    resized = cv2.resize(crop_rgb_01, (config.IMAGE_SIZE, config.IMAGE_SIZE))
    x = tf.keras.applications.mobilenet_v2.preprocess_input(resized * 255.0)
    x = np.expand_dims(x, 0)
    preds = model(x, training=False)
    probs = preds["labels"].numpy()[0]
    box = preds["boxes"].numpy()[0]
    cls_id = int(np.argmax(probs))
    score = float(probs[cls_id])
    return cls_id, score, box


def evaluate_classification(model, crops: list[dict]) -> dict:
    y_true, y_pred = [], []
    for c in crops:
        img = np.asarray(Image.open(c["image_path"]).convert("RGB"), np.float32) / 255.0
        y0, x0, y1, x1 = c["crop"]
        crop = img[y0:y1, x0:x1]
        if crop.size == 0:
            continue
        cls_id, _, _ = classify_crop(model, crop)
        y_true.append(c["label"])
        y_pred.append(cls_id)
    metrics = classification_metrics(np.array(y_true), np.array(y_pred))
    return metrics


def detect_full_image(model, face_det: YuNetFaceDetector, bgr: np.ndarray, conf: float):
    """YuNet proposals → MobileNetV2 mask classifier (+ box refine in crop)."""
    h, w = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    proposals = face_det.detect(bgr)
    detections = []
    for box_norm, face_score in proposals:
        ymin, xmin, ymax, xmax = box_norm
        # pad crop like training
        cy0 = max(0, int((ymin - 0.05) * h))
        cx0 = max(0, int((xmin - 0.05) * w))
        cy1 = min(h, int((ymax + 0.05) * h))
        cx1 = min(w, int((xmax + 0.05) * w))
        crop = rgb[cy0:cy1, cx0:cx1]
        if crop.size == 0:
            continue
        cls_id, cls_score, refined = classify_crop(model, crop)
        score = cls_score * float(face_score)
        if score < conf:
            continue
        # Map refined box back to full-image normalized coords
        ch = max(cy1 - cy0, 1)
        cw = max(cx1 - cx0, 1)
        ry0 = (cy0 + refined[0] * ch) / h
        rx0 = (cx0 + refined[1] * cw) / w
        ry1 = (cy0 + refined[2] * ch) / h
        rx1 = (cx0 + refined[3] * cw) / w
        # Fallback to proposal if refine is degenerate
        if ry1 <= ry0 or rx1 <= rx0:
            final = box_norm
        else:
            final = np.array([ry0, rx0, ry1, rx1], dtype=np.float32)
        detections.append((final, cls_id, score))
    detections.sort(key=lambda t: -t[2])
    return detections


def evaluate_detection(model, images: list[dict], conf: float) -> dict:
    face_det = YuNetFaceDetector()
    all_records = []
    gt_counts: dict[int, int] = {}
    for item in images:
        bgr = cv2.imread(item["image_path"])
        if bgr is None:
            continue
        preds = detect_full_image(model, face_det, bgr, conf)
        gts = [
            (item["boxes"][i], int(item["labels"][i]))
            for i in range(len(item["labels"]))
        ]
        recs, counts = match_detections(preds, gts, config.IOU_THRESHOLD)
        all_records.extend(recs)
        for k, v in counts.items():
            gt_counts[k] = gt_counts.get(k, 0) + v
    return compute_detection_metrics(all_records, gt_counts)


def evaluate(
    split: str = "test",
    conf_threshold: float = config.CONF_THRESHOLD,
    num_viz: int = 10,
    seed: int = config.SEED,
):
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    config.PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)

    splits = load_splits()
    model = load_trained_model()

    print(f"Evaluating classification on {len(splits[split]['crops'])} {split} crops...")
    cls_metrics = evaluate_classification(model, splits[split]["crops"])
    print(f"Evaluating detection mAP on {len(splits[split]['images'])} {split} images...")
    det_metrics = evaluate_detection(model, splits[split]["images"], conf_threshold)

    combined = {
        "classification": cls_metrics,
        "detection": det_metrics,
        "conf_threshold": conf_threshold,
        "iou_threshold": config.IOU_THRESHOLD,
        "split": split,
    }
    out_json = config.METRICS_DIR / f"metrics_{split}.json"
    out_json.write_text(json.dumps(combined, indent=2))
    plot_confusion_matrix(cls_metrics["confusion_matrix"], config.FIGURES_DIR / "confusion_matrix.png")

    print("\n========== Classification Report (face crops) ==========")
    print(f"Accuracy: {cls_metrics['accuracy']:.4f}")
    print(f"{'class':28s} {'P':>7s} {'R':>7s} {'F1':>7s} {'N':>5s}")
    for name, row in cls_metrics["per_class"].items():
        print(
            f"{name:28s} {row['precision']:7.3f} {row['recall']:7.3f} "
            f"{row['f1']:7.3f} {row['support']:5d}"
        )

    print("\n========== Detection Report (YuNet + CNN) ==========")
    print(f"mAP@0.5: {det_metrics['mAP@0.5']:.4f}")
    print(f"{'class':28s} {'P':>7s} {'R':>7s} {'F1':>7s} {'AP':>7s} {'N':>5s}")
    for name, row in det_metrics["per_class"].items():
        print(
            f"{name:28s} {row['precision']:7.3f} {row['recall']:7.3f} "
            f"{row['f1']:7.3f} {row['ap']:7.3f} {row['support']:5d}"
        )
    print("====================================================\n")

    # Overlay predictions on N random test images
    face_det = YuNetFaceDetector()
    rng = random.Random(seed)
    images = splits[split]["images"]
    sample = images if len(images) <= num_viz else rng.sample(images, num_viz)
    viz_paths = []
    for i, item in enumerate(sample):
        bgr = cv2.imread(item["image_path"])
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        # resize display to model size for consistent overlays
        disp = cv2.resize(rgb, (config.IMAGE_SIZE, config.IMAGE_SIZE))
        preds = detect_full_image(model, face_det, bgr, conf_threshold)
        pr_boxes = (
            np.array([p[0] for p in preds], dtype=np.float32)
            if preds
            else np.zeros((0, 4), np.float32)
        )
        pr_ids = [p[1] for p in preds]
        gt_boxes = item["boxes"]
        gt_ids = [int(x) for x in item["labels"]]
        out = config.PREDICTIONS_DIR / f"test_overlay_{i:02d}.png"
        save_prediction_figure(
            disp,
            gt_boxes,
            gt_ids,
            pr_boxes,
            pr_ids,
            out,
            title=Path(item["image_path"]).name,
        )
        overlay = draw_boxes_tf(disp, pr_boxes, pr_ids)
        Image.fromarray(overlay).save(config.PREDICTIONS_DIR / f"pred_only_{i:02d}.png")
        viz_paths.append(str(out))
        print(f"  wrote {out}")

    (config.METRICS_DIR / "eval_manifest.json").write_text(
        json.dumps(
            {
                "metrics_path": str(out_json),
                "overlays": viz_paths,
                "mAP@0.5": det_metrics["mAP@0.5"],
                "classification_accuracy": cls_metrics["accuracy"],
            },
            indent=2,
        )
    )
    return combined


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--conf", type=float, default=config.CONF_THRESHOLD)
    p.add_argument("--num-viz", type=int, default=10)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate(split=args.split, conf_threshold=args.conf, num_viz=args.num_viz)
