"""Visualization helpers using ``tf.image.draw_bounding_boxes``."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from . import config
from .metrics import decode_ground_truth, decode_predictions


def _color_for_class(cls_id: int) -> tuple[float, float, float]:
    name = config.IDX_TO_CLASS.get(cls_id, "no_object")
    return config.CLASS_COLORS[name]


def draw_boxes_tf(
    image: np.ndarray | tf.Tensor,
    boxes: np.ndarray,
    class_ids: list[int] | None = None,
    scores: list[float] | None = None,
) -> np.ndarray:
    """Overlay boxes with ``tf.image.draw_bounding_boxes`` and return uint8 RGB."""
    if isinstance(image, np.ndarray):
        img = image.astype(np.float32)
        if img.max() > 1.5:
            img = img / 255.0
    else:
        img = image.numpy().astype(np.float32)

    if img.ndim == 3:
        img_b = np.expand_dims(img, 0)
    else:
        img_b = img

    if boxes.size == 0:
        out = (np.clip(img_b[0], 0, 1) * 255).astype(np.uint8)
        return out

    boxes_b = boxes.reshape(1, -1, 4).astype(np.float32)

    # Per-box colors: draw sequentially so each class gets its color
    canvas = tf.convert_to_tensor(img_b, dtype=tf.float32)
    if class_ids is None:
        colors = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
        canvas = tf.image.draw_bounding_boxes(canvas, boxes_b, colors)
    else:
        for i, cls_id in enumerate(class_ids):
            color = np.array([_color_for_class(int(cls_id))], dtype=np.float32)
            one = boxes_b[:, i : i + 1, :]
            canvas = tf.image.draw_bounding_boxes(canvas, one, color)

    out = canvas.numpy()[0]
    out = (np.clip(out, 0, 1) * 255).astype(np.uint8)

    # Annotate labels with matplotlib-free OpenCV-style text via PIL optional;
    # keep pixel overlay here and let callers add legends.
    _ = scores  # reserved for callers that stamp text
    return out


def save_prediction_figure(
    image_01: np.ndarray,
    pred_boxes: np.ndarray,
    pred_labels: np.ndarray,
    true_boxes: np.ndarray,
    true_labels: np.ndarray,
    true_mask: np.ndarray,
    out_path: Path | str,
    conf_threshold: float = config.CONF_THRESHOLD,
    title: str = "",
) -> Path:
    """Save side-by-side GT vs prediction figure."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    preds = decode_predictions(pred_boxes, pred_labels, conf_threshold)
    gts = decode_ground_truth(true_boxes, true_labels, true_mask)

    gt_boxes = np.array([g[0] for g in gts], dtype=np.float32) if gts else np.zeros((0, 4), np.float32)
    gt_ids = [g[1] for g in gts]
    pr_boxes = np.array([p[0] for p in preds], dtype=np.float32) if preds else np.zeros((0, 4), np.float32)
    pr_ids = [p[1] for p in preds]
    pr_scores = [p[2] for p in preds]

    img_gt = draw_boxes_tf(image_01, gt_boxes, gt_ids)
    img_pr = draw_boxes_tf(image_01, pr_boxes, pr_ids, pr_scores)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].imshow(img_gt)
    axes[0].set_title("Ground Truth")
    axes[0].axis("off")
    axes[1].imshow(img_pr)
    axes[1].set_title("Predictions")
    axes[1].axis("off")

    legend = " | ".join(
        f"{name}" for name in config.CLASS_NAMES
    )
    fig.suptitle((title + "\n" if title else "") + legend, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_history(history: dict, out_path: Path | str) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, key in zip(axes, ["loss", "box_loss", "cls_loss"]):
        if key in history:
            ax.plot(history[key], label="train")
        val_key = f"val_{key}"
        if val_key in history:
            ax.plot(history[val_key], label="val")
        ax.set_title(key)
        ax.set_xlabel("epoch")
        ax.legend()
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out_path
