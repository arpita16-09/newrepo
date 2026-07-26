#!/usr/bin/env python3
"""End-to-end assignment pipeline: download → train → evaluate → TFLite."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-tflite", action="store_true")
    args = parser.parse_args()

    from scripts.download_dataset import main as download

    download()

    if not args.skip_train:
        from src.train import train

        train(epochs=args.epochs, batch_size=args.batch_size, fine_tune=True)

    from src.evaluate import evaluate

    evaluate(split="test", num_viz=10)

    if not args.skip_tflite:
        from src.export_tflite import export_tflite

        export_tflite(quantize=True)

    print("\nPipeline complete.")
    print("Streamlit app:  streamlit run app/streamlit_app.py")


if __name__ == "__main__":
    main()
