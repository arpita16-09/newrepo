"""Detection metrics: IoU, mAP@0.5, per-class Precision / Recall / F1."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from . import config


def box_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """IoU between two boxes in ``[ymin, xmin, ymax, xmax]`` format."""
    yA = max(box_a[0], box_b[0])
    xA = max(box_a[1], box_b[1])
    yB = min(box_a[2], box_b[2])
    xB = min(box_a[3], box_b[3])
    inter = max(0.0, yB - yA) * max(0.0, xB - xA)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def decode_predictions(
    pred_boxes: np.ndarray,
    pred_labels: np.ndarray,
    conf_threshold: float = config.CONF_THRESHOLD,
) -> list[tuple[np.ndarray, int, float]]:
    """Decode one image's predictions into (box, class_id, score) list.

    Ignores the ``no_object`` class.
    """
    results = []
    for i in range(pred_boxes.shape[0]):
        probs = pred_labels[i]
        cls_id = int(np.argmax(probs))
        score = float(probs[cls_id])
        if cls_id == config.CLASS_TO_IDX["no_object"]:
            continue
        if score < conf_threshold:
            continue
        box = pred_boxes[i].astype(np.float32)
        # Ensure valid ordering
        ymin, xmin, ymax, xmax = box
        if ymax <= ymin or xmax <= xmin:
            continue
        results.append((box, cls_id, score))
    # Highest confidence first
    results.sort(key=lambda t: -t[2])
    return results


def decode_ground_truth(
    true_boxes: np.ndarray,
    true_labels: np.ndarray,
    true_mask: np.ndarray,
) -> list[tuple[np.ndarray, int]]:
    gt = []
    for i in range(true_boxes.shape[0]):
        if true_mask[i] < 0.5:
            continue
        cls_id = int(np.argmax(true_labels[i]))
        if cls_id == config.CLASS_TO_IDX["no_object"]:
            continue
        gt.append((true_boxes[i].astype(np.float32), cls_id))
    return gt


def match_detections(
    predictions: list[tuple[np.ndarray, int, float]],
    ground_truth: list[tuple[np.ndarray, int]],
    iou_threshold: float = config.IOU_THRESHOLD,
) -> tuple[list[dict[str, Any]], dict[int, int]]:
    """Greedy IoU matching. Returns per-prediction records and GT counts."""
    gt_used = [False] * len(ground_truth)
    gt_counts: dict[int, int] = defaultdict(int)
    for _, cls_id in ground_truth:
        gt_counts[cls_id] += 1

    records = []
    for box, cls_id, score in predictions:
        matched = False
        best_iou = 0.0
        best_j = -1
        for j, (gt_box, gt_cls) in enumerate(ground_truth):
            if gt_used[j] or gt_cls != cls_id:
                continue
            iou = box_iou(box, gt_box)
            if iou > best_iou:
                best_iou = iou
                best_j = j
        if best_j >= 0 and best_iou >= iou_threshold:
            gt_used[best_j] = True
            matched = True
        records.append(
            {
                "class_id": cls_id,
                "score": score,
                "tp": int(matched),
                "fp": int(not matched),
                "iou": best_iou,
            }
        )
    return records, dict(gt_counts)


def average_precision(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """11-point-style interpolated AP over the precision–recall curve."""
    if recalls.size == 0:
        return 0.0
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def compute_detection_metrics(
    all_pred_records: list[dict[str, Any]],
    gt_counts: dict[int, int],
    class_ids: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    """Compute per-class Precision / Recall / F1 and mAP@IoU threshold."""
    if class_ids is None:
        class_ids = tuple(range(config.NUM_OBJECT_CLASSES))

    per_class: dict[str, Any] = {}
    aps = []

    for cls_id in class_ids:
        name = config.IDX_TO_CLASS[cls_id]
        cls_recs = [r for r in all_pred_records if r["class_id"] == cls_id]
        cls_recs.sort(key=lambda r: -r["score"])
        npos = int(gt_counts.get(cls_id, 0))

        if not cls_recs:
            precision = 0.0 if npos > 0 else 0.0
            recall = 0.0
            f1 = 0.0
            ap = 0.0
            tp = fp = 0
        else:
            tps = np.array([r["tp"] for r in cls_recs], dtype=np.float64)
            fps = np.array([r["fp"] for r in cls_recs], dtype=np.float64)
            tp_cum = np.cumsum(tps)
            fp_cum = np.cumsum(fps)
            recalls = tp_cum / max(npos, 1)
            precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)
            ap = average_precision(recalls, precisions)
            tp = int(tp_cum[-1])
            fp = int(fp_cum[-1])
            precision = float(tp / max(tp + fp, 1))
            recall = float(tp / max(npos, 1))
            f1 = (
                float(2 * precision * recall / (precision + recall))
                if (precision + recall) > 0
                else 0.0
            )

        per_class[name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "ap": ap,
            "support": npos,
            "tp": tp if cls_recs else 0,
            "fp": fp if cls_recs else 0,
        }
        aps.append(ap)

    map50 = float(np.mean(aps)) if aps else 0.0
    return {"mAP@0.5": map50, "per_class": per_class}
