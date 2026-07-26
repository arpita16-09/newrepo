# Face Mask Detection (CNN / MobileNetV2)

Ready-to-submit deep-learning assignment for public-area face-mask surveillance.

**Dataset:** [Face Mask Detection (Andrew MVD)](https://www.kaggle.com/datasets/andrewmvd/face-mask-detection) — Pascal VOC XML annotations, 3 classes:

| Class | Meaning |
|-------|---------|
| `with_mask` | Mask worn correctly |
| `without_mask` | No mask |
| `mask_weared_incorrect` | Mask worn incorrectly |

**Implementation path (Path A):** ImageNet-pretrained **MobileNetV2** feature extractor with:
- a **classification head** (3 mask classes)
- a **bounding-box regression head** (face box refined inside each crop)

Trained with **combined loss = MSE (boxes) + Categorical Cross-Entropy (classes)** on padded face crops parsed from VOC XML.

**Full-image inference:** OpenCV **YuNet** face detector proposes faces → MobileNetV2 classifies each crop and refines the box → NMS-free scored detections. Visualized with `tf.image.draw_bounding_boxes`.

---

## Project layout

```
face_mask_detection/
├── app/
│   ├── inference.py          # OpenCV + TF SavedModel inference
│   └── streamlit_app.py      # Web demo
├── notebooks/
│   └── Face_Mask_Detection_Assignment.ipynb
├── report/
│   └── REPORT.md
├── scripts/
│   ├── download_dataset.py
│   └── run_pipeline.py
├── src/
│   ├── config.py
│   ├── data_loader.py        # VOC XML → face crops + TF datasets
│   ├── model.py              # MobileNetV2 + box/class heads
│   ├── losses.py             # Combined MSE + CCE + custom train_step
│   ├── face_detector.py      # OpenCV YuNet proposals
│   ├── metrics.py            # P/R/F1 + mAP@0.5
│   ├── train.py
│   ├── evaluate.py
│   ├── visualize.py
│   └── export_tflite.py
└── outputs/
```

---

## Setup

```bash
cd face_mask_detection
pip install -r requirements.txt
python scripts/download_dataset.py
```

Uses [`kagglehub`](https://github.com/Kaggle/kagglehub) (no API token needed for this public dataset).

---

## Train

```bash
python -m src.train --epochs 12 --batch-size 32
```

Pipeline:

1. Parse Pascal VOC XML → absolute + normalized boxes  
2. Build padded **face crops** (one sample per annotated face)  
3. Split images **70% / 15% / 15%** (crops inherit their image split — no leakage)  
4. Augment: flip, small rotate, color jitter  
5. Phase 1: freeze MobileNetV2, train heads (warmup-cosine LR)  
6. Phase 2: fine-tune top backbone layers  
7. Export `outputs/models/saved_model/` + `.keras`

---

## Evaluate & visualize

```bash
python -m src.evaluate --split test --num-viz 10
```

Reports:

- **Classification** Precision / Recall / F1 / Accuracy on held-out face crops  
- **Detection mAP @ IoU=0.5** on full images (YuNet + CNN)  
- 10 random test overlays in `outputs/predictions/` (`tf.image.draw_bounding_boxes`)

---

## Deploy

### Streamlit

```bash
streamlit run app/streamlit_app.py
```

### OpenCV + SavedModel

```python
from app.inference import MaskDetectorInference
import cv2

det = MaskDetectorInference()
frame = cv2.imread("image.jpg")
cv2.imshow("masks", det.annotate(frame))
```

### TFLite (FP16 quantized)

```bash
python -m src.export_tflite
```

---

## One-shot pipeline

```bash
python scripts/run_pipeline.py --epochs 12
```

---

## Design summary

| Piece | Choice |
|-------|--------|
| Backbone | ImageNet **MobileNetV2** |
| Train samples | Padded face crops from VOC boxes |
| Class head | Dense → softmax (3 classes) |
| Box head | Dense → sigmoid (4) refined box in crop |
| Loss | `λ_box · MSE + λ_cls · CCE` |
| Full-image detect | OpenCV YuNet → CNN classify/refine |
| Input size | `224 × 224` |
| Augmentation | flip, rotate, color jitter |

See `report/REPORT.md` for quantitative results after training.
