"""Export and quantize the detector to TensorFlow Lite."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config
from src.data_loader import load_splits
from src.evaluate import load_trained_model


def _representative_dataset(num_samples: int = 100):
    splits = load_splits()
    items = splits["train"][:num_samples]

    def gen():
        for item in items:
            raw = tf.io.read_file(item["image_path"])
            image = tf.io.decode_image(raw, channels=3, expand_animations=False)
            image = tf.image.convert_image_dtype(image, tf.float32)
            image = tf.image.resize(image, (config.IMAGE_SIZE, config.IMAGE_SIZE))
            image = tf.keras.applications.mobilenet_v2.preprocess_input(image * 255.0)
            yield [tf.expand_dims(image, 0)]

    return gen


def export_tflite(
    quantize: bool = True,
    out_path: Path | str | None = None,
) -> Path:
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model = load_trained_model()

    # Concrete function for dict-output Keras model
    @tf.function(input_signature=[tf.TensorSpec([1, config.IMAGE_SIZE, config.IMAGE_SIZE, 3], tf.float32)])
    def serving(x):
        return model(x, training=False)

    concrete = serving.get_concrete_function()
    converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete])

    if quantize:
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.representative_dataset = _representative_dataset()
        # Float16 quantization — robust on CPU without full int8 I/O constraints
        converter.target_spec.supported_types = [tf.float16]
        suffix = "fp16"
    else:
        suffix = "fp32"

    tflite_model = converter.convert()
    out_path = Path(out_path or config.MODELS_DIR / f"mask_detector_{suffix}.tflite")
    out_path.write_bytes(tflite_model)
    print(f"Wrote TFLite model ({len(tflite_model) / 1e6:.2f} MB) → {out_path}")

    # Quick sanity check
    interpreter = tf.lite.Interpreter(model_path=str(out_path))
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()[0]
    dummy = np.zeros(inp["shape"], dtype=np.float32)
    interpreter.set_tensor(inp["index"], dummy)
    interpreter.invoke()
    outs = interpreter.get_output_details()
    print("TFLite outputs:")
    for o in outs:
        print(f"  {o['name']}: shape={o['shape']} dtype={o['dtype']}")
    return out_path


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--no-quantize", action="store_true")
    p.add_argument("--out", type=str, default=None)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    export_tflite(quantize=not args.no_quantize, out_path=args.out)
