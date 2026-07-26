"""Train the MobileNetV2 face-mask detector."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

# Allow `python -m src.train` and `python src/train.py`
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config
from src.data_loader import (
    build_tf_dataset,
    create_splits,
    load_dataset_index,
    load_splits,
    save_splits,
)
from src.losses import MaskDetector
from src.model import build_mask_detector, unfreeze_backbone_top
from src.visualize import plot_history


def ensure_dataset_linked() -> None:
    """Symlink KaggleHub cache into project data/raw if needed."""
    if config.IMAGES_DIR.exists() and config.ANNOTATIONS_DIR.exists():
        return
    try:
        import kagglehub

        src = Path(kagglehub.dataset_download(config.KAGGLE_DATASET))
    except Exception as exc:  # noqa: BLE001
        raise FileNotFoundError(
            "Dataset not found. Run scripts/download_dataset.py first."
        ) from exc

    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name in ("images", "annotations"):
        dst = config.RAW_DIR / name
        if dst.exists():
            continue
        src_sub = src / name
        if src_sub.exists():
            dst.symlink_to(src_sub, target_is_directory=True)


def prepare_splits(force: bool = False):
    if config.SPLITS_PATH.exists() and not force:
        print(f"Loading existing splits from {config.SPLITS_PATH}")
        return load_splits()
    print("Parsing VOC annotations and creating train/val/test splits...")
    records = load_dataset_index()
    print(f"  Found {len(records)} annotated images")
    splits = create_splits(records)
    save_splits(splits)
    for k, v in splits.items():
        print(f"  {k}: {len(v)}")
    return splits


class SaveBaseModel(keras.callbacks.Callback):
    """Checkpoint the underlying Functional model (not the MaskDetector wrapper)."""

    def __init__(self, base_model: keras.Model, path: Path):
        super().__init__()
        self.base_model = base_model
        self.path = Path(path)
        self.best = np.inf

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        val = logs.get("val_loss")
        if val is not None and val < self.best:
            self.best = float(val)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.base_model.save(str(self.path))
            print(f"\n  ✓ saved best base model (val_loss={self.best:.4f}) → {self.path}")


class WarmupCosineDecay(keras.optimizers.schedules.LearningRateSchedule):
    def __init__(self, base_lr, steps_per_epoch, epochs, warmup_epochs=2):
        super().__init__()
        self.base_lr = float(base_lr)
        self.total = int(steps_per_epoch * epochs)
        self.warmup = int(steps_per_epoch * warmup_epochs)

    def __call__(self, step):
        step = tf.cast(step, tf.float32)
        warmup = tf.cast(self.warmup, tf.float32)
        total = tf.cast(self.total, tf.float32)
        warm = self.base_lr * (step + 1.0) / tf.maximum(warmup, 1.0)
        progress = (step - warmup) / tf.maximum(total - warmup, 1.0)
        cosine = self.base_lr * 0.5 * (1.0 + tf.cos(3.14159265 * tf.clip_by_value(progress, 0, 1)))
        return tf.where(step < warmup, warm, cosine)

    def get_config(self):
        return {
            "base_lr": self.base_lr,
            "total": self.total,
            "warmup": self.warmup,
        }


def train(
    epochs: int = config.EPOCHS,
    batch_size: int = config.BATCH_SIZE,
    fine_tune: bool = True,
    force_splits: bool = False,
):
    ensure_dataset_linked()
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)

    tf.keras.utils.set_random_seed(config.SEED)
    splits = prepare_splits(force=force_splits)

    train_ds = build_tf_dataset(splits["train"], training=True, batch_size=batch_size)
    val_ds = build_tf_dataset(splits["val"], training=False, batch_size=batch_size)

    steps = max(len(splits["train"]) // batch_size, 1)
    lr_schedule = WarmupCosineDecay(config.LEARNING_RATE, steps, epochs)

    base = build_mask_detector(freeze_backbone=True)
    model = MaskDetector(base)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr_schedule))

    # Build weights with one batch
    for batch in train_ds.take(1):
        _ = model(batch[0], training=False)

    ckpt_path = config.MODELS_DIR / "best_mask_detector.keras"
    save_cb = SaveBaseModel(base, ckpt_path)
    callbacks = [
        save_cb,
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=6, restore_best_weights=True
        ),
        keras.callbacks.CSVLogger(str(config.METRICS_DIR / "training_log.csv")),
    ]

    print(base.summary())
    print(f"\nPhase 1: train heads (frozen MobileNetV2) for {epochs} epochs")
    history1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
    )

    history = {k: list(v) for k, v in history1.history.items()}

    if fine_tune and config.FINE_TUNE_EPOCHS > 0:
        print(f"\nPhase 2: fine-tune top backbone layers for {config.FINE_TUNE_EPOCHS} epochs")
        unfreeze_backbone_top(base, config.UNFREEZE_TOP_LAYERS)
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=config.FINE_TUNE_LR)
        )
        history2 = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=config.FINE_TUNE_EPOCHS,
            callbacks=callbacks,
        )
        for k, v in history2.history.items():
            history.setdefault(k, []).extend(list(v))

    # Save final SavedModel + keras
    saved_model_dir = config.MODELS_DIR / "saved_model"
    if saved_model_dir.exists():
        shutil.rmtree(saved_model_dir)
    base.save(str(config.MODELS_DIR / "mask_detector_final.keras"))
    # Export inference-friendly SavedModel (base model with dict outputs)
    tf.saved_model.save(base, str(saved_model_dir))
    print(f"SavedModel written to {saved_model_dir}")

    plot_history(history, config.FIGURES_DIR / "training_curves.png")
    (config.METRICS_DIR / "history.json").write_text(json.dumps(history, indent=2))

    # Also persist a lightweight weights-only checkpoint for Streamlit/TFLite
    base.save_weights(str(config.MODELS_DIR / "mask_detector.weights.h5"))
    return model, base, history


def parse_args():
    p = argparse.ArgumentParser(description="Train face-mask detector")
    p.add_argument("--epochs", type=int, default=config.EPOCHS)
    p.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    p.add_argument("--no-fine-tune", action="store_true")
    p.add_argument("--force-splits", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(
        epochs=args.epochs,
        batch_size=args.batch_size,
        fine_tune=not args.no_fine_tune,
        force_splits=args.force_splits,
    )
