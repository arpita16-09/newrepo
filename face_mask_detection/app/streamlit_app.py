"""Streamlit web app for Face Mask Detection (OpenCV + TF SavedModel)."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.inference import MaskDetectorInference  # noqa: E402
from src import config  # noqa: E402

st.set_page_config(
    page_title="Face Mask Detection",
    page_icon=":shield:",
    layout="wide",
)


@st.cache_resource
def load_detector(conf: float) -> MaskDetectorInference:
    return MaskDetectorInference(conf_threshold=conf)


def main():
    st.title("Face Mask Detection")
    st.caption(
        "YuNet face proposals + MobileNetV2 (box refine + class heads) · "
        "with_mask · without_mask · mask_weared_incorrect"
    )

    with st.sidebar:
        st.header("Settings")
        conf = st.slider("Confidence threshold", 0.1, 0.9, float(config.CONF_THRESHOLD), 0.05)
        st.markdown(
            """
**Legend**
- green — `with_mask`
- red — `without_mask`
- orange — `mask_weared_incorrect`
"""
        )
        st.markdown("---")
        st.markdown(
            f"Model dir: `{config.MODELS_DIR}`\n\n"
            "Train with `python -m src.train` then refresh."
        )

    detector = load_detector(conf)

    tab_upload, tab_sample = st.tabs(["Upload image", "Sample from test split"])

    with tab_upload:
        uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])
        if uploaded is not None:
            pil = Image.open(uploaded).convert("RGB")
            bgr = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
            dets = detector.detect(bgr)
            annotated = detector.annotate(bgr, dets)
            col1, col2 = st.columns(2)
            col1.image(pil, caption="Input", use_container_width=True)
            col2.image(
                cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                caption=f"Detections ({len(dets)})",
                use_container_width=True,
            )
            if dets:
                st.dataframe(
                    [
                        {
                            "class": d["class_name"],
                            "score": round(d["score"], 3),
                            "box_xyxy": d["box_xyxy"],
                        }
                        for d in dets
                    ]
                )

    with tab_sample:
        splits_path = config.SPLITS_PATH
        if not splits_path.exists():
            st.warning("No splits.json yet — run training / data prep first.")
        else:
            import json

            splits = json.loads(splits_path.read_text())
            test_items = splits.get("test", {}).get("images", [])
            if not test_items:
                st.warning("Test split is empty.")
            else:
                idx = st.number_input("Test image index", 0, len(test_items) - 1, 0)
                path = test_items[int(idx)]["image_path"]
                bgr = cv2.imread(path)
                if bgr is None:
                    st.error(f"Could not read {path}")
                else:
                    dets = detector.detect(bgr)
                    annotated = detector.annotate(bgr, dets)
                    st.image(
                        cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                        caption=Path(path).name,
                        use_container_width=True,
                    )


if __name__ == "__main__":
    main()
