"""Evaluate detector: mAP@0.5, per-class P/R/F1, overlay 10 test images."""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config
from src.data_loader import load_splits
from src.metrics import (
    compute_detection_metrics,
    decode_ground_truth,
    decode_predictions,
    match_detections,
)
from src.model import build_mask_detector
from src.visualize import draw_boxes_tf, save_prediction_figure


def load_trained_model(weights_or_keras: Path | str | None = None):
    """Load best keras model or rebuild + weights."""
    keras_path = Path(weights_or_keras or config.MODELS_DIR / "mask_detector_final.keras")
    best_path = config.MODELS_DIR / "best_mask_detector.keras"
    for path in (keras_path, best_path):
        if path.exists():
            print(f"Loading model from {path}")
            return tf.keras.models.load_model(path, compile=False)

    weights = config.MODELS_DIR / "mask_detector.weights.h5"
    model = build_mask_detector(freeze_backbone=False)
    # Build
    model(tf.zeros((1, config.IMAGE_SIZE, config.IMAGE_SIZE, 3)))
    if weights.exists():
        model.load_weights(str(weights))
        print(f"Loaded weights from {weights}")
    else:
        raise FileNotFoundError("No trained model found. Run src/train.py first.")
    return model


def _load_image_01(path: str) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    img = img.resize((config.IMAGE_SIZE, config.IMAGE_SIZE))
    arr = np.asarray(img).astype(np.float32) / 255.0
    return arr


def predict_item(model, item: dict):
    image_01 = _load_image_01(item["image_path"])
    x = tf.keras.applications.mobilenet_v2.preprocess_input(image_01 * 255.0)
    x = np.expand_dims(x, 0)
    preds = model(x, training=False)
    if isinstance(preds, dict):
        boxes = preds["boxes"].numpy()[0]
        labels = preds["labels"].numpy()[0]
    else:
        # SavedModel / tuple fallback
        boxes, labels = preds[0].numpy()[0], preds[1].numpy()[0]
    return image_01, boxes, labels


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
    items = splits[split]
    model = load_trained_model()

    all_records = []
    gt_counts: dict[int, int] = defaultdict(int)

    print(f"Evaluating {len(items)} {split} images...")
    for item in items:
        image_01, pred_boxes, pred_labels = predict_item(model, item)
        preds = decode_predictions(pred_boxes, pred_labels, conf_threshold)
        gts = decode_ground_truth(item["boxes"], item["labels"], item["mask"])
        records, counts = match_detections(preds, gts, config.IOU_THRESHOLD)
        all_records.extend(records)
        for k, v in counts.items():
            gt_counts[k] += v
        _ = image_01  # silence lint in loop

    metrics = compute_detection_metrics(all_records, dict(gt_counts))
    out_json = config.METRICS_DIR / f"metrics_{split}.json"
    out_json.write_text(json.dumps(metrics, indent=2))

    # Pretty print
    print("\n========== Detection Report ==========")
    print(f"Split           : {split}")
    print(f"IoU threshold   : {config.IOU_THRESHOLD}")
    print(f"Conf threshold  : {conf_threshold}")
    print(f"mAP@0.5         : {metrics['mAP@0.5']:.4f}")
    print("\nPer-class Precision / Recall / F1 / AP:")
    print(f"{'class':28s} {'P':>7s} {'R':>7s} {'F1':>7s} {'AP':>7s} {'N':>5s}")
    for name, row in metrics["per_class"].items():
        print(
            f"{name:28s} {row['precision']:7.3f} {row['recall']:7.3f} "
            f"{row['f1']:7.3f} {row['ap']:7.3f} {row['support']:5d}"
        )
    print("======================================\n")

    # Overlay predictions on N random test images
    rng = random.Random(seed)
    sample = items if len(items) <= num_viz else rng.sample(items, num_viz)
    viz_paths = []
    for i, item in enumerate(sample):
        image_01, pred_boxes, pred_labels = predict_item(model, item)
        out = config.PREDICTIONS_DIR / f"test_overlay_{i:02d}.png"
        save_prediction_figure(
            image_01,
            pred_boxes,
            pred_labels,
            item["boxes"],
            item["labels"],
            item["mask"],
            out,
            conf_threshold=conf_threshold,
            title=Path(item["image_path"]).name,
        )
        # Also save a pure prediction overlay for the report gallery
        preds = decode_predictions(pred_boxes, pred_labels, conf_threshold)
        pr_boxes = (
            np.array([p[0] for p in preds], dtype=np.float32)
            if preds
            else np.zeros((0, 4), np.float32)
        )
        pr_ids = [p[1] for p in preds]
        overlay = draw_boxes_tf(image_01, pr_boxes, pr_ids)
        Image.fromarray(overlay).save(config.PREDICTIONS_DIR / f"pred_only_{i:02d}.png")
        viz_paths.append(str(out))
        print(f"  wrote {out}")

    manifest = {
        "metrics_path": str(out_json),
        "overlays": viz_paths,
        "mAP@0.5": metrics["mAP@0.5"],
    }
    (config.METRICS_DIR / "eval_manifest.json").write_text(json.dumps(manifest, indent=2))
    return metrics


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--conf", type=float, default=config.CONF_THRESHOLD)
    p.add_argument("--num-viz", type=int, default=10)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate(split=args.split, conf_threshold=args.conf, num_viz=args.num_viz)
