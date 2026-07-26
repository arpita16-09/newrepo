"""Combined loss: MSE (box refinement) + Categorical CrossEntropy (class)."""

from __future__ import annotations

import tensorflow as tf
from tensorflow import keras

from . import config


def detection_loss(
    y_true_boxes,
    y_true_labels,
    y_pred_boxes,
    y_pred_labels,
    box_weight: float = config.BOX_LOSS_WEIGHT,
    cls_weight: float = config.CLS_LOSS_WEIGHT,
):
    """L = λ_box * MSE(boxes) + λ_cls * CCE(classes)."""
    box_loss = tf.reduce_mean(tf.square(y_true_boxes - y_pred_boxes))
    cls_loss = tf.reduce_mean(
        keras.losses.categorical_crossentropy(y_true_labels, y_pred_labels)
    )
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
        self.acc_tracker = keras.metrics.CategoricalAccuracy(name="accuracy")

    def call(self, inputs, training=False):
        return self.base_model(inputs, training=training)

    def _compute(self, data, training):
        x, y = data
        preds = self.base_model(x, training=training)
        total, box_l, cls_l = detection_loss(
            y["boxes"],
            y["labels"],
            preds["boxes"],
            preds["labels"],
            box_weight=self.box_weight,
            cls_weight=self.cls_weight,
        )
        return total, box_l, cls_l, preds

    def train_step(self, data):
        with tf.GradientTape() as tape:
            total, box_l, cls_l, preds = self._compute(data, training=True)
        grads = tape.gradient(total, self.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.trainable_variables))
        _, y = data
        self.loss_tracker.update_state(total)
        self.box_loss_tracker.update_state(box_l)
        self.cls_loss_tracker.update_state(cls_l)
        self.acc_tracker.update_state(y["labels"], preds["labels"])
        return {m.name: m.result() for m in self.metrics}

    def test_step(self, data):
        total, box_l, cls_l, preds = self._compute(data, training=False)
        _, y = data
        self.loss_tracker.update_state(total)
        self.box_loss_tracker.update_state(box_l)
        self.cls_loss_tracker.update_state(cls_l)
        self.acc_tracker.update_state(y["labels"], preds["labels"])
        return {m.name: m.result() for m in self.metrics}

    @property
    def metrics(self):
        return [
            self.loss_tracker,
            self.box_loss_tracker,
            self.cls_loss_tracker,
            self.acc_tracker,
        ]
