"""Combined detection loss: masked MSE (boxes) + categorical CE (classes)."""

from __future__ import annotations

import tensorflow as tf
from tensorflow import keras

from . import config


class CombinedDetectionLoss(keras.losses.Loss):
    """L = λ_box * masked_MSE(boxes) + λ_cls * CCE(classes)."""

    def __init__(
        self,
        box_weight: float = config.BOX_LOSS_WEIGHT,
        cls_weight: float = config.CLS_LOSS_WEIGHT,
        name: str = "combined_detection_loss",
    ):
        super().__init__(name=name)
        self.box_weight = box_weight
        self.cls_weight = cls_weight
        self.mse = keras.losses.MeanSquaredError(reduction=keras.losses.Reduction.NONE)
        self.cce = keras.losses.CategoricalCrossentropy(
            reduction=keras.losses.Reduction.NONE
        )

    def call(self, y_true, y_pred):
        # y_true / y_pred are dicts when using a custom train step; for
        # model.compile with multiple outputs we wrap via a training model.
        raise NotImplementedError("Use detection_loss() functional form with train_step.")


def detection_loss(
    y_true_boxes,
    y_true_labels,
    y_true_mask,
    y_pred_boxes,
    y_pred_labels,
    box_weight: float = config.BOX_LOSS_WEIGHT,
    cls_weight: float = config.CLS_LOSS_WEIGHT,
):
    """Compute scalar combined loss for a batch.

    Parameters
    ----------
    y_true_boxes : (B, M, 4)
    y_true_labels : (B, M, C) one-hot
    y_true_mask : (B, M) 1 for real objects, 0 for padded slots
    y_pred_boxes : (B, M, 4)
    y_pred_labels : (B, M, C)
    """
    # Box MSE only on real objects
    per_coord = tf.square(y_true_boxes - y_pred_boxes)  # (B, M, 4)
    per_box_mse = tf.reduce_mean(per_coord, axis=-1)  # (B, M)
    mask = tf.cast(y_true_mask, tf.float32)
    denom = tf.maximum(tf.reduce_sum(mask), 1.0)
    box_loss = tf.reduce_sum(per_box_mse * mask) / denom

    # Classification on all slots (padded → no_object)
    per_box_cce = keras.losses.categorical_crossentropy(y_true_labels, y_pred_labels)
    cls_loss = tf.reduce_mean(per_box_cce)

    total = box_weight * box_loss + cls_weight * cls_loss
    return total, box_loss, cls_loss


class MaskDetector(keras.Model):
    """Keras Model wrapper with custom train/test step for combined loss."""

    def __init__(self, base_model: keras.Model, box_weight=None, cls_weight=None, **kwargs):
        super().__init__(**kwargs)
        self.base_model = base_model
        self.box_weight = box_weight if box_weight is not None else config.BOX_LOSS_WEIGHT
        self.cls_weight = cls_weight if cls_weight is not None else config.CLS_LOSS_WEIGHT
        self.loss_tracker = keras.metrics.Mean(name="loss")
        self.box_loss_tracker = keras.metrics.Mean(name="box_loss")
        self.cls_loss_tracker = keras.metrics.Mean(name="cls_loss")

    def call(self, inputs, training=False):
        return self.base_model(inputs, training=training)

    def _compute(self, data, training):
        x, y = data
        preds = self.base_model(x, training=training)
        total, box_l, cls_l = detection_loss(
            y["boxes"],
            y["labels"],
            y["mask"],
            preds["boxes"],
            preds["labels"],
            box_weight=self.box_weight,
            cls_weight=self.cls_weight,
        )
        return total, box_l, cls_l

    def train_step(self, data):
        with tf.GradientTape() as tape:
            total, box_l, cls_l = self._compute(data, training=True)
        grads = tape.gradient(total, self.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.trainable_variables))
        self.loss_tracker.update_state(total)
        self.box_loss_tracker.update_state(box_l)
        self.cls_loss_tracker.update_state(cls_l)
        return {m.name: m.result() for m in self.metrics}

    def test_step(self, data):
        total, box_l, cls_l = self._compute(data, training=False)
        self.loss_tracker.update_state(total)
        self.box_loss_tracker.update_state(box_l)
        self.cls_loss_tracker.update_state(cls_l)
        return {m.name: m.result() for m in self.metrics}

    @property
    def metrics(self):
        return [self.loss_tracker, self.box_loss_tracker, self.cls_loss_tracker]

    def get_config(self):
        return {
            "box_weight": self.box_weight,
            "cls_weight": self.cls_weight,
        }
