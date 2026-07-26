"""Pascal VOC XML parsing, TF dataset construction, and augmentation."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

from . import config


def parse_voc_xml(xml_path: Path | str) -> dict[str, Any]:
    """Parse one Pascal VOC annotation file into a TensorFlow-friendly dict.

    Returns normalized boxes in ``[ymin, xmin, ymax, xmax]`` format (0–1)
    relative to the original image size — ready for resize + model heads.
    """
    xml_path = Path(xml_path)
    root = ET.parse(xml_path).getroot()

    filename = root.findtext("filename")
    width = float(root.findtext("size/width"))
    height = float(root.findtext("size/height"))

    boxes: list[list[float]] = []
    labels: list[int] = []

    for obj in root.findall("object"):
        name = obj.findtext("name")
        if name not in config.CLASS_TO_IDX or name == "no_object":
            continue
        bnd = obj.find("bndbox")
        xmin = float(bnd.findtext("xmin"))
        ymin = float(bnd.findtext("ymin"))
        xmax = float(bnd.findtext("xmax"))
        ymax = float(bnd.findtext("ymax"))

        # Clamp + normalize to [0, 1], TensorFlow box order: yxyx
        ymin_n = np.clip(ymin / height, 0.0, 1.0)
        xmin_n = np.clip(xmin / width, 0.0, 1.0)
        ymax_n = np.clip(ymax / height, 0.0, 1.0)
        xmax_n = np.clip(xmax / width, 0.0, 1.0)
        if ymax_n <= ymin_n or xmax_n <= xmin_n:
            continue

        boxes.append([ymin_n, xmin_n, ymax_n, xmax_n])
        labels.append(config.CLASS_TO_IDX[name])

    return {
        "filename": filename,
        "width": width,
        "height": height,
        "boxes": np.asarray(boxes, dtype=np.float32),
        "labels": np.asarray(labels, dtype=np.int32),
        "xml_path": str(xml_path),
    }


def load_dataset_index(
    images_dir: Path | str | None = None,
    annotations_dir: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Load and pair every VOC XML with its image path."""
    images_dir = Path(images_dir or config.IMAGES_DIR)
    annotations_dir = Path(annotations_dir or config.ANNOTATIONS_DIR)

    records: list[dict[str, Any]] = []
    for xml_path in sorted(annotations_dir.glob("*.xml")):
        ann = parse_voc_xml(xml_path)
        if ann["boxes"].size == 0:
            continue
        image_path = images_dir / ann["filename"]
        if not image_path.exists():
            # Some dumps use .jpg while XML says .png (or vice versa)
            stem = Path(ann["filename"]).stem
            candidates = list(images_dir.glob(stem + ".*"))
            if not candidates:
                continue
            image_path = candidates[0]
        ann["image_path"] = str(image_path)
        records.append(ann)
    return records


def _pad_targets(
    boxes: np.ndarray,
    labels: np.ndarray,
    max_boxes: int = config.MAX_BOXES,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pad / truncate boxes & one-hot labels; return objectness mask."""
    n = len(boxes)
    if n > max_boxes:
        # Keep largest faces when an image is crowded
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        keep = np.argsort(-areas)[:max_boxes]
        boxes = boxes[keep]
        labels = labels[keep]
        n = max_boxes

    padded_boxes = np.zeros((max_boxes, 4), dtype=np.float32)
    padded_labels = np.zeros((max_boxes, config.NUM_CLASSES), dtype=np.float32)
    mask = np.zeros((max_boxes,), dtype=np.float32)

    if n:
        padded_boxes[:n] = boxes[:n]
        for i, lab in enumerate(labels[:n]):
            padded_labels[i, int(lab)] = 1.0
        mask[:n] = 1.0

    # Empty slots → no_object class
    for i in range(n, max_boxes):
        padded_labels[i, config.CLASS_TO_IDX["no_object"]] = 1.0

    return padded_boxes, padded_labels, mask


def encode_record(record: dict[str, Any]) -> dict[str, Any]:
    """Encode one annotation record into fixed-size model targets."""
    boxes, labels, mask = _pad_targets(record["boxes"], record["labels"])
    return {
        "image_path": record["image_path"],
        "boxes": boxes,
        "labels": labels,
        "mask": mask,
    }


def create_splits(
    records: list[dict[str, Any]],
    seed: int = config.SEED,
    train_ratio: float = config.TRAIN_RATIO,
    val_ratio: float = config.VAL_RATIO,
) -> dict[str, list[dict[str, Any]]]:
    """Stratify-free random split into train / val / test."""
    indices = np.arange(len(records))
    train_idx, temp_idx = train_test_split(
        indices, train_size=train_ratio, random_state=seed, shuffle=True
    )
    relative_val = val_ratio / (1.0 - train_ratio)
    val_idx, test_idx = train_test_split(
        temp_idx, train_size=relative_val, random_state=seed, shuffle=True
    )

    def take(idxs: np.ndarray) -> list[dict[str, Any]]:
        return [encode_record(records[i]) for i in idxs]

    splits = {
        "train": take(train_idx),
        "val": take(val_idx),
        "test": take(test_idx),
    }
    return splits


def save_splits(splits: dict[str, list[dict[str, Any]]], path: Path | str | None = None) -> Path:
    path = Path(path or config.SPLITS_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    serializable = {}
    for split, items in splits.items():
        serializable[split] = [
            {
                "image_path": item["image_path"],
                "boxes": item["boxes"].tolist(),
                "labels": item["labels"].tolist(),
                "mask": item["mask"].tolist(),
            }
            for item in items
        ]
    path.write_text(json.dumps(serializable, indent=2))
    return path


def load_splits(path: Path | str | None = None) -> dict[str, list[dict[str, Any]]]:
    path = Path(path or config.SPLITS_PATH)
    raw = json.loads(path.read_text())
    splits: dict[str, list[dict[str, Any]]] = {}
    for split, items in raw.items():
        splits[split] = [
            {
                "image_path": item["image_path"],
                "boxes": np.asarray(item["boxes"], dtype=np.float32),
                "labels": np.asarray(item["labels"], dtype=np.float32),
                "mask": np.asarray(item["mask"], dtype=np.float32),
            }
            for item in items
        ]
    return splits


# ---------------------------------------------------------------------------
# tf.data pipeline
# ---------------------------------------------------------------------------

def _decode_and_resize(path: tf.Tensor) -> tf.Tensor:
    raw = tf.io.read_file(path)
    image = tf.io.decode_image(raw, channels=3, expand_animations=False)
    image = tf.image.convert_image_dtype(image, tf.float32)  # [0, 1]
    image = tf.image.resize(image, (config.IMAGE_SIZE, config.IMAGE_SIZE))
    return image


def _rotate_image(image: tf.Tensor, max_radians: float = 0.14) -> tf.Tensor:
    """Small random rotation (±max_radians) via projective transform."""
    angle = tf.random.uniform((), minval=-max_radians, maxval=max_radians)
    cos = tf.cos(angle)
    sin = tf.sin(angle)
    cx, cy = 0.5, 0.5
    a0, a1 = cos, sin
    a2 = (1.0 - cos) * cx - sin * cy
    b0, b1 = -sin, cos
    b2 = sin * cx + (1.0 - cos) * cy
    transform = tf.reshape(tf.stack([a0, a1, a2, b0, b1, b2, 0.0, 0.0]), (1, 8))
    image = tf.expand_dims(image, 0)
    image = tf.raw_ops.ImageProjectiveTransformV3(
        images=image,
        transforms=transform,
        output_shape=tf.shape(image)[1:3],
        interpolation="BILINEAR",
        fill_mode="REFLECT",
        fill_value=0.0,
    )
    return tf.squeeze(image, 0)


def _augment(image: tf.Tensor, boxes: tf.Tensor, labels: tf.Tensor, mask: tf.Tensor):
    """Train-time augmentation: horizontal flip, small rotate, color jitter."""
    # Horizontal flip — update xmin/xmax for TensorFlow yxyx boxes
    if tf.random.uniform(()) > 0.5:
        image = tf.image.flip_left_right(image)
        ymin, xmin, ymax, xmax = tf.unstack(boxes, axis=-1)
        boxes = tf.stack([ymin, 1.0 - xmax, ymax, 1.0 - xmin], axis=-1)

    # Mild rotation (±8°). Boxes kept as-is (acceptable for small angles).
    if tf.random.uniform(()) > 0.5:
        image = _rotate_image(image, max_radians=0.14)

    # Color jitter
    image = tf.image.random_brightness(image, max_delta=0.15)
    image = tf.image.random_contrast(image, lower=0.85, upper=1.15)
    image = tf.image.random_saturation(image, lower=0.85, upper=1.15)
    image = tf.image.random_hue(image, max_delta=0.03)
    image = tf.clip_by_value(image, 0.0, 1.0)

    return image, boxes, labels, mask


def _parse_sample(image_path, boxes, labels, mask, training: bool):
    image = _decode_and_resize(image_path)
    if training:
        image, boxes, labels, mask = _augment(image, boxes, labels, mask)
    # MobileNetV2 preprocess: scale to [-1, 1]
    image_pp = tf.keras.applications.mobilenet_v2.preprocess_input(image * 255.0)
    targets = {"boxes": boxes, "labels": labels, "mask": mask}
    return image_pp, targets


def build_tf_dataset(
    items: list[dict[str, Any]],
    training: bool = False,
    batch_size: int = config.BATCH_SIZE,
    shuffle: bool | None = None,
) -> tf.data.Dataset:
    """Build a performant ``tf.data.Dataset`` from encoded split items."""
    if shuffle is None:
        shuffle = training

    image_paths = [x["image_path"] for x in items]
    boxes = np.stack([x["boxes"] for x in items]).astype(np.float32)
    labels = np.stack([x["labels"] for x in items]).astype(np.float32)
    masks = np.stack([x["mask"] for x in items]).astype(np.float32)

    ds = tf.data.Dataset.from_tensor_slices((image_paths, boxes, labels, masks))
    if shuffle:
        ds = ds.shuffle(buffer_size=min(len(items), 512), seed=config.SEED)

    def _map(path, b, l, m):
        return _parse_sample(path, b, l, m, training=training)

    ds = ds.map(_map, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds
