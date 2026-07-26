# Face Mask Detection (CNN / MobileNetV2)

Ready-to-submit deep-learning assignment for public-area face-mask surveillance.

**Dataset:** [Face Mask Detection (Andrew MVD)](https://www.kaggle.com/datasets/andrewmvd/face-mask-detection) — Pascal VOC XML annotations, 3 classes:

| Class | Meaning |
|-------|---------|
| `with_mask` | Mask worn correctly |
| `without_mask` | No mask |
| `mask_weared_incorrect` | Mask worn incorrectly |

**Implementation path:** MobileNetV2 feature extractor + custom bounding-box regression head + classification head, trained with **masked MSE (boxes) + Categorical Cross-Entropy (classes)**.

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
│   └── REPORT.md             # Metrics, analysis, screenshots
├── scripts/
│   ├── download_dataset.py
│   └── run_pipeline.py       # download → train → eval → TFLite
├── src/
│   ├── config.py
│   ├── data_loader.py        # VOC XML → TF datasets + augmentation
│   ├── model.py              # MobileNetV2 detector
│   ├── losses.py             # Combined loss + custom train_step
│   ├── metrics.py            # mAP@0.5, Precision / Recall / F1
│   ├── train.py
│   ├── evaluate.py           # Metrics + 10 test overlays
│   ├── visualize.py          # tf.image.draw_bounding_boxes
│   └── export_tflite.py      # FP16 quantized TFLite
└── outputs/                  # models, figures, metrics, predictions
```

---

## Setup

```bash
cd face_mask_detection
python -m venv .venv && source .venv/bin/activate   # optional
pip install -r requirements.txt
python scripts/download_dataset.py
```

The download script uses [`kagglehub`](https://github.com/Kaggle/kagglehub) (no API token required for this public dataset) and symlinks images/annotations into `data/raw/`.

---

## Train

```bash
python -m src.train --epochs 20 --batch-size 16
```

What this does:

1. Parses every Pascal VOC XML → normalized `[ymin, xmin, ymax, xmax]` boxes + one-hot labels  
2. Pads / truncates to `MAX_BOXES=15` objects per image  
3. Splits **70% / 15% / 15%** train / val / test (`data/splits.json`)  
4. Applies flip, small rotate, color jitter on the training set  
5. Phase 1: frozen MobileNetV2 + warmup-cosine LR  
6. Phase 2: fine-tune top backbone layers  
7. Exports `outputs/models/saved_model/` and `.keras` checkpoints  

---

## Evaluate & visualize

```bash
python -m src.evaluate --split test --num-viz 10
```

Reports:

- **mAP @ IoU = 0.5**
- Per-class **Precision / Recall / F1 / AP**
- 10 random test overlays in `outputs/predictions/` (via `tf.image.draw_bounding_boxes`)

---

## Deploy

### Streamlit web app

```bash
streamlit run app/streamlit_app.py
```

### OpenCV + SavedModel (programmatic)

```python
from app.inference import MaskDetectorInference
import cv2

det = MaskDetectorInference()
frame = cv2.imread("some_image.jpg")
cv2.imshow("masks", det.annotate(frame))
```

### TFLite quantization

```bash
python -m src.export_tflite          # FP16 quantized
python -m src.export_tflite --no-quantize
```

---

## One-shot pipeline

```bash
python scripts/run_pipeline.py --epochs 12
```

---

## Design notes (Path A)

| Piece | Choice |
|-------|--------|
| Backbone | ImageNet-pretrained **MobileNetV2** |
| Box head | Dense → `(MAX_BOXES, 4)` sigmoid |
| Class head | Dense → `(MAX_BOXES, 4)` softmax (`3` mask classes + `no_object`) |
| Loss | `λ_box · masked_MSE + λ_cls · CCE` |
| Input size | `224 × 224` |
| Augmentation | horizontal flip, ±8° rotate, brightness/contrast/saturation/hue |

See `report/REPORT.md` for quantitative results after training.
