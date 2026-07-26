"""Visualization helpers using ``tf.image.draw_bounding_boxes``."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from . import config


def _color_for_class(cls_id: int) -> tuple[float, float, float]:
    name = config.IDX_TO_CLASS.get(int(cls_id), "with_mask")
    return config.CLASS_COLORS[name]


def draw_boxes_tf(
    image: np.ndarray | tf.Tensor,
    boxes: np.ndarray,
    class_ids: list[int] | None = None,
) -> np.ndarray:
    """Overlay boxes with ``tf.image.draw_bounding_boxes``; return uint8 RGB."""
    if isinstance(image, np.ndarray):
        img = image.astype(np.float32)
        if img.max() > 1.5:
            img = img / 255.0
    else:
        img = image.numpy().astype(np.float32)

    img_b = np.expand_dims(img, 0) if img.ndim == 3 else img
    if boxes is None or len(boxes) == 0:
        return (np.clip(img_b[0], 0, 1) * 255).astype(np.uint8)

    boxes_b = np.asarray(boxes, dtype=np.float32).reshape(1, -1, 4)
    canvas = tf.convert_to_tensor(img_b, dtype=tf.float32)
    if class_ids is None:
        canvas = tf.image.draw_bounding_boxes(
            canvas, boxes_b, np.array([[1.0, 0.0, 0.0]], np.float32)
        )
    else:
        for i, cls_id in enumerate(class_ids):
            color = np.array([_color_for_class(cls_id)], dtype=np.float32)
            canvas = tf.image.draw_bounding_boxes(
                canvas, boxes_b[:, i : i + 1, :], color
            )
    out = (np.clip(canvas.numpy()[0], 0, 1) * 255).astype(np.uint8)
    return out


def save_prediction_figure(
    image_01: np.ndarray,
    gt_boxes: np.ndarray,
    gt_labels: list[int],
    pred_boxes: np.ndarray,
    pred_labels: list[int],
    out_path: Path | str,
    title: str = "",
) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    img_gt = draw_boxes_tf(image_01, gt_boxes, gt_labels)
    img_pr = draw_boxes_tf(image_01, pred_boxes, pred_labels)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].imshow(img_gt)
    axes[0].set_title("Ground Truth")
    axes[0].axis("off")
    axes[1].imshow(img_pr)
    axes[1].set_title("Predictions (YuNet + MobileNetV2)")
    axes[1].axis("off")
    legend = " | ".join(config.CLASS_NAMES)
    fig.suptitle((title + "\n" if title else "") + legend, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_history(history: dict, out_path: Path | str) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    keys = [k for k in ("loss", "box_loss", "cls_loss", "accuracy") if k in history]
    fig, axes = plt.subplots(1, len(keys), figsize=(4 * len(keys), 4))
    if len(keys) == 1:
        axes = [axes]
    for ax, key in zip(axes, keys):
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


def plot_confusion_matrix(cm: list[list[int]], out_path: Path | str) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(arr, cmap="Blues")
    ax.set_xticks(range(len(config.CLASS_NAMES)))
    ax.set_yticks(range(len(config.CLASS_NAMES)))
    ax.set_xticklabels(config.CLASS_NAMES, rotation=30, ha="right")
    ax.set_yticklabels(config.CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            ax.text(j, i, str(arr[i, j]), ha="center", va="center")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out_path
