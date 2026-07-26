#!/usr/bin/env python3
"""Download the Kaggle Face Mask Detection dataset and link it into data/raw."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402


def main() -> Path:
    import kagglehub

    print(f"Downloading {config.KAGGLE_DATASET} via kagglehub...")
    src = Path(kagglehub.dataset_download(config.KAGGLE_DATASET))
    print(f"Cached at: {src}")

    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name in ("images", "annotations"):
        dst = config.RAW_DIR / name
        src_sub = src / name
        if not src_sub.exists():
            raise FileNotFoundError(f"Expected folder missing: {src_sub}")
        if dst.is_symlink() or dst.exists():
            if dst.is_symlink():
                dst.unlink()
            elif dst.is_dir():
                # Keep existing real directory
                print(f"Keeping existing {dst}")
                continue
        dst.symlink_to(src_sub, target_is_directory=True)
        print(f"Linked {dst} → {src_sub}")

    n_img = len(list(config.IMAGES_DIR.glob("*")))
    n_ann = len(list(config.ANNOTATIONS_DIR.glob("*.xml")))
    print(f"Ready: {n_img} images, {n_ann} annotations")
    return src


if __name__ == "__main__":
    main()
