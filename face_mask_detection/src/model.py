"""MobileNetV2 face-mask classifier + box refinement head (Path A)."""

from __future__ import annotations

from tensorflow import keras
from tensorflow.keras import layers

from . import config


def build_mask_detector(
    image_size: int = config.IMAGE_SIZE,
    num_classes: int = config.NUM_CLASSES,
    freeze_backbone: bool = config.FREEZE_BACKBONE,
) -> keras.Model:
    """MobileNetV2 feature extractor with classification + box heads.

    Trained on padded face crops:
    - ``labels``: softmax over 3 mask classes
    - ``boxes``: refined face box inside the crop ``[ymin,xmin,ymax,xmax]``
    """
    inputs = keras.Input(shape=(image_size, image_size, 3), name="image")

    backbone = keras.applications.MobileNetV2(
        input_shape=(image_size, image_size, 3),
        include_top=False,
        weights="imagenet",
    )
    backbone.trainable = not freeze_backbone

    x = backbone(inputs)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(0.3, name="dropout")(x)
    x = layers.Dense(256, activation="relu", name="fc")(x)

    labels = layers.Dense(num_classes, activation="softmax", name="labels")(x)
    boxes = layers.Dense(4, activation="sigmoid", name="boxes")(x)

    return keras.Model(
        inputs=inputs,
        outputs={"boxes": boxes, "labels": labels},
        name="mask_detector",
    )


def unfreeze_backbone_top(model: keras.Model, n_layers: int = config.UNFREEZE_TOP_LAYERS) -> None:
    backbone = None
    for layer in model.layers:
        if isinstance(layer, keras.Model) and "mobilenet" in layer.name:
            backbone = layer
            break
    if backbone is None:
        return
    backbone.trainable = True
    for layer in backbone.layers[:-n_layers]:
        layer.trainable = False
    for layer in backbone.layers[-n_layers:]:
        layer.trainable = True
