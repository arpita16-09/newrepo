"""Pascal VOC XML parsing, face-crop dataset, and augmentation."""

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
    """Parse one Pascal VOC annotation into TensorFlow-friendly fields.

    Boxes are absolute pixel coords ``[ymin, xmin, ymax, xmax]`` plus
    normalized copies.
    """
    xml_path = Path(xml_path)
    root = ET.parse(xml_path).getroot()

    filename = root.findtext("filename")
    width = float(root.findtext("size/width"))
    height = float(root.findtext("size/height"))

    boxes_px: list[list[float]] = []
    boxes_norm: list[list[float]] = []
    labels: list[int] = []

    for obj in root.findall("object"):
        name = obj.findtext("name")
        if name not in config.CLASS_TO_IDX:
            continue
        bnd = obj.find("bndbox")
        xmin = float(bnd.findtext("xmin"))
        ymin = float(bnd.findtext("ymin"))
        xmax = float(bnd.findtext("xmax"))
        ymax = float(bnd.findtext("ymax"))
        xmin = float(np.clip(xmin, 0, width - 1))
        ymin = float(np.clip(ymin, 0, height - 1))
        xmax = float(np.clip(xmax, xmin + 1, width))
        ymax = float(np.clip(ymax, ymin + 1, height))

        boxes_px.append([ymin, xmin, ymax, xmax])
        boxes_norm.append(
            [ymin / height, xmin / width, ymax / height, xmax / width]
        )
        labels.append(config.CLASS_TO_IDX[name])

    return {
        "filename": filename,
        "width": width,
        "height": height,
        "boxes_px": np.asarray(boxes_px, dtype=np.float32),
        "boxes": np.asarray(boxes_norm, dtype=np.float32),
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
            stem = Path(ann["filename"]).stem
            candidates = list(images_dir.glob(stem + ".*"))
            if not candidates:
                continue
            image_path = candidates[0]
        ann["image_path"] = str(image_path)
        records.append(ann)
    return records


def _padded_crop_window(
    box_px: np.ndarray,
    img_h: int,
    img_w: int,
    pad: float = config.CROP_PAD,
) -> tuple[int, int, int, int, np.ndarray]:
    """Return crop window (y0,x0,y1,x1) and face box normalized inside the crop."""
    ymin, xmin, ymax, xmax = box_px
    bh = ymax - ymin
    bw = xmax - xmin
    y0 = max(0, int(ymin - pad * bh))
    x0 = max(0, int(xmin - pad * bw))
    y1 = min(img_h, int(ymax + pad * bh))
    x1 = min(img_w, int(xmax + pad * bw))
    # Ensure non-empty
    if y1 <= y0:
        y1 = min(img_h, y0 + 1)
    if x1 <= x0:
        x1 = min(img_w, x0 + 1)

    ch = float(y1 - y0)
    cw = float(x1 - x0)
    box_in_crop = np.array(
        [
            (ymin - y0) / ch,
            (xmin - x0) / cw,
            (ymax - y0) / ch,
            (xmax - x0) / cw,
        ],
        dtype=np.float32,
    )
    box_in_crop = np.clip(box_in_crop, 0.0, 1.0)
    return y0, x0, y1, x1, box_in_crop


def build_crop_index(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Expand image records into per-face crop samples."""
    crops: list[dict[str, Any]] = []
    for rec in records:
        h, w = int(rec["height"]), int(rec["width"])
        for box_px, box_norm, lab in zip(
            rec["boxes_px"], rec["boxes"], rec["labels"]
        ):
            y0, x0, y1, x1, box_in_crop = _padded_crop_window(box_px, h, w)
            crops.append(
                {
                    "image_path": rec["image_path"],
                    "crop": [y0, x0, y1, x1],
                    "box": box_in_crop.tolist(),  # face box inside crop
                    "box_norm_full": box_norm.tolist(),  # in full image
                    "label": int(lab),
                    "source_image": rec["image_path"],
                }
            )
    return crops


def create_splits(
    records: list[dict[str, Any]],
    seed: int = config.SEED,
    train_ratio: float = config.TRAIN_RATIO,
    val_ratio: float = config.VAL_RATIO,
) -> dict[str, Any]:
    """Split by *image* first (avoid leakage), then expand to face crops."""
    indices = np.arange(len(records))
    train_idx, temp_idx = train_test_split(
        indices, train_size=train_ratio, random_state=seed, shuffle=True
    )
    relative_val = val_ratio / (1.0 - train_ratio)
    val_idx, test_idx = train_test_split(
        temp_idx, train_size=relative_val, random_state=seed, shuffle=True
    )

    def take(idxs: np.ndarray) -> dict[str, Any]:
        imgs = [records[i] for i in idxs]
        return {"images": imgs, "crops": build_crop_index(imgs)}

    return {
        "train": take(train_idx),
        "val": take(val_idx),
        "test": take(test_idx),
    }


def save_splits(splits: dict[str, Any], path: Path | str | None = None) -> Path:
    path = Path(path or config.SPLITS_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)

    def ser_image(rec: dict[str, Any]) -> dict[str, Any]:
        return {
            "image_path": rec["image_path"],
            "width": rec["width"],
            "height": rec["height"],
            "boxes": rec["boxes"].tolist(),
            "boxes_px": rec["boxes_px"].tolist(),
            "labels": rec["labels"].tolist(),
        }

    out = {}
    for split, payload in splits.items():
        out[split] = {
            "images": [ser_image(r) for r in payload["images"]],
            "crops": payload["crops"],
        }
    path.write_text(json.dumps(out))
    return path


def load_splits(path: Path | str | None = None) -> dict[str, Any]:
    path = Path(path or config.SPLITS_PATH)
    raw = json.loads(path.read_text())
    splits: dict[str, Any] = {}
    for split, payload in raw.items():
        images = []
        for item in payload["images"]:
            images.append(
                {
                    "image_path": item["image_path"],
                    "width": item["width"],
                    "height": item["height"],
                    "boxes": np.asarray(item["boxes"], dtype=np.float32),
                    "boxes_px": np.asarray(item["boxes_px"], dtype=np.float32),
                    "labels": np.asarray(item["labels"], dtype=np.int32),
                }
            )
        crops = payload["crops"]
        splits[split] = {"images": images, "crops": crops}
    return splits


# ---------------------------------------------------------------------------
# tf.data pipeline (face crops)
# ---------------------------------------------------------------------------

def _load_crop(image_path, crop, box, label, training: bool):
    raw = tf.io.read_file(image_path)
    image = tf.io.decode_image(raw, channels=3, expand_animations=False)
    image = tf.image.convert_image_dtype(image, tf.float32)
    y0, x0, y1, x1 = crop[0], crop[1], crop[2], crop[3]
    # dynamic slice
    cropped = image[y0:y1, x0:x1, :]
    cropped = tf.image.resize(cropped, (config.IMAGE_SIZE, config.IMAGE_SIZE))

    if training:
        if tf.random.uniform(()) > 0.5:
            cropped = tf.image.flip_left_right(cropped)
            ymin, xmin, ymax, xmax = tf.unstack(box)
            box = tf.stack([ymin, 1.0 - xmax, ymax, 1.0 - xmin])
        # Small random rotation (±8°) via projective transform
        if tf.random.uniform(()) > 0.5:
            angle = tf.random.uniform((), -0.14, 0.14)
            cos, sin = tf.cos(angle), tf.sin(angle)
            cx = cy = 0.5
            transform = tf.reshape(
                tf.stack(
                    [
                        cos,
                        sin,
                        (1.0 - cos) * cx - sin * cy,
                        -sin,
                        cos,
                        sin * cx + (1.0 - cos) * cy,
                        0.0,
                        0.0,
                    ]
                ),
                (1, 8),
            )
            cropped = tf.raw_ops.ImageProjectiveTransformV3(
                images=tf.expand_dims(cropped, 0),
                transforms=transform,
                output_shape=tf.shape(cropped)[:2],
                interpolation="BILINEAR",
                fill_mode="REFLECT",
                fill_value=0.0,
            )
            cropped = tf.squeeze(cropped, 0)
        cropped = tf.image.random_brightness(cropped, 0.15)
        cropped = tf.image.random_contrast(cropped, 0.85, 1.15)
        cropped = tf.image.random_saturation(cropped, 0.85, 1.15)
        cropped = tf.clip_by_value(cropped, 0.0, 1.0)

    image_pp = tf.keras.applications.mobilenet_v2.preprocess_input(cropped * 255.0)
    label_oh = tf.one_hot(label, config.NUM_CLASSES)
    return image_pp, {"boxes": box, "labels": label_oh}


def build_tf_dataset(
    crops: list[dict[str, Any]],
    training: bool = False,
    batch_size: int = config.BATCH_SIZE,
    shuffle: bool | None = None,
) -> tf.data.Dataset:
    if shuffle is None:
        shuffle = training

    paths = [c["image_path"] for c in crops]
    crop_arr = np.asarray([c["crop"] for c in crops], dtype=np.int32)
    boxes = np.asarray([c["box"] for c in crops], dtype=np.float32)
    labels = np.asarray([c["label"] for c in crops], dtype=np.int32)

    ds = tf.data.Dataset.from_tensor_slices((paths, crop_arr, boxes, labels))
    if shuffle:
        ds = ds.shuffle(buffer_size=min(len(crops), 2048), seed=config.SEED)

    def _map(path, crop, box, label):
        return _load_crop(path, crop, box, label, training=training)

    ds = ds.map(_map, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds
