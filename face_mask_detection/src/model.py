"""MobileNetV2-based multi-box face-mask detector (Path A)."""

from __future__ import annotations

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from . import config


def build_mask_detector(
    image_size: int = config.IMAGE_SIZE,
    max_boxes: int = config.MAX_BOXES,
    num_classes: int = config.NUM_CLASSES,
    freeze_backbone: bool = config.FREEZE_BACKBONE,
) -> keras.Model:
    """Build detector: MobileNetV2 feature extractor + box + class heads.

    Outputs
    -------
    boxes : (batch, max_boxes, 4)  — sigmoid-normalized [ymin, xmin, ymax, xmax]
    labels : (batch, max_boxes, num_classes) — per-box softmax (incl. no_object)
    """
    inputs = keras.Input(shape=(image_size, image_size, 3), name="image")

    backbone = keras.applications.MobileNetV2(
        input_shape=(image_size, image_size, 3),
        include_top=False,
        weights="imagenet",
    )
    backbone.trainable = not freeze_backbone

    # Keep some spatial signal before pooling for better localization
    x = backbone(inputs)  # (7, 7, 1280) at 224×224
    x = layers.Conv2D(256, 1, padding="same", activation="relu", name="proj_conv")(x)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(512, activation="relu", name="fc_shared")(x)
    x = layers.Dropout(0.3, name="dropout")(x)

    # Regression head — bounding boxes
    box_raw = layers.Dense(max_boxes * 4, activation="sigmoid", name="box_dense")(x)
    boxes = layers.Reshape((max_boxes, 4), name="boxes")(box_raw)

    # Classification head — per-box class distribution
    cls_raw = layers.Dense(max_boxes * num_classes, name="cls_dense")(x)
    cls_logits = layers.Reshape((max_boxes, num_classes), name="cls_logits")(cls_raw)
    labels = layers.Softmax(axis=-1, name="labels")(cls_logits)

    model = keras.Model(inputs=inputs, outputs={"boxes": boxes, "labels": labels}, name="mask_detector")
    return model


def unfreeze_backbone_top(model: keras.Model, n_layers: int = config.UNFREEZE_TOP_LAYERS) -> None:
    """Unfreeze the last ``n_layers`` of the MobileNetV2 backbone for fine-tuning."""
    backbone = None
    for layer in model.layers:
        if isinstance(layer, keras.Model) and layer.name.startswith("mobilenet"):
            backbone = layer
            break
    if backbone is None:
        # Fallback: unfreeze by name pattern
        mobile_layers = [l for l in model.layers if "mobilenet" in l.name or "block_" in l.name]
        for layer in mobile_layers[-n_layers:]:
            layer.trainable = True
        return

    backbone.trainable = True
    for layer in backbone.layers[:-n_layers]:
        layer.trainable = False
    for layer in backbone.layers[-n_layers:]:
        layer.trainable = True
