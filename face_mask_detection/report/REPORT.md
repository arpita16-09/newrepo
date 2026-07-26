# Face Mask Detection — Assignment Report

**Student role:** Deep Learning Intern (Smart Surveillance)  
**Task:** CNN-based face-mask object detection for public areas  
**Dataset:** [andrewmvd/face-mask-detection](https://www.kaggle.com/datasets/andrewmvd/face-mask-detection)  
**Path chosen:** Path A — MobileNetV2 feature extractor + box regression + class heads  

---

## 1. Problem statement

Post-pandemic public venues (airports, stations, malls) may require monitoring whether people wear face masks correctly. This project builds a detector that, given an RGB image, predicts **bounding boxes** and one of three classes:

1. `with_mask`
2. `without_mask`
3. `mask_weared_incorrect`

---

## 2. Dataset & preprocessing

| Item | Value |
|------|------:|
| Images | 853 |
| Annotated objects | 4072 |
| Annotation format | Pascal VOC XML |
| Class counts | with_mask 3232 · without_mask 717 · mask_weared_incorrect 123 |

**Pipeline**

1. Parse VOC XML (`src/data_loader.py::parse_voc_xml`)  
2. Normalize boxes to `[ymin, xmin, ymax, xmax] ∈ [0, 1]`  
3. Resize images to **224×224**  
4. Encode labels as one-hot over 4 classes (3 object classes + `no_object` for padded slots)  
5. Pad / truncate to **MAX_BOXES = 15** (largest faces kept when crowded)  
6. Split **70% / 15% / 15%** → train / val / test (`data/splits.json`)

**Augmentation (train only):** horizontal flip (boxes mirrored), small rotation (±8°), color jitter (brightness / contrast / saturation / hue).

---

## 3. Model architecture (Path A)

```
Input 224×224×3
   └─ MobileNetV2 (ImageNet, include_top=False)
         └─ Conv2D(256, 1×1, ReLU)
               └─ GlobalAveragePooling2D
                     └─ Dense(512, ReLU) + Dropout(0.3)
                           ├─ Dense → Reshape (15, 4)  sigmoid   → boxes
                           └─ Dense → Reshape (15, 4)  Softmax → labels
```

**Loss**

\[
\mathcal{L} = \lambda_{\text{box}}\,\mathrm{MSE}_{\text{masked}}(\hat{b}, b) + \lambda_{\text{cls}}\,\mathrm{CCE}(\hat{c}, c)
\]

with \(\lambda_{\text{box}}=5\), \(\lambda_{\text{cls}}=1\). Box MSE is masked so padded slots do not contribute.

**Optimization**

- Phase 1: freeze backbone, Adam + warmup-cosine LR (base \(10^{-3}\))  
- Phase 2: unfreeze last 30 MobileNet layers, Adam \(10^{-4}\)  

Training uses a custom `MaskDetector` Keras model (`train_step` / `test_step`) so the combined dict loss works cleanly with `model.fit()`.

---

## 4. Results

> Numbers below are filled automatically after `python -m src.evaluate`.

<!-- METRICS_TABLE_START -->
| Metric | Value |
|--------|------:|
| mAP @ IoU=0.5 | _pending training_ |

| Class | Precision | Recall | F1 | AP | Support |
|-------|----------:|-------:|---:|---:|--------:|
| with_mask | — | — | — | — | — |
| without_mask | — | — | — | — | — |
| mask_weared_incorrect | — | — | — | — | — |
<!-- METRICS_TABLE_END -->

### Qualitative results

Ten random test images with GT vs prediction overlays are saved under:

- `outputs/predictions/test_overlay_00.png` … `test_overlay_09.png`
- Prediction-only overlays: `outputs/predictions/pred_only_*.png`
- Training curves: `outputs/figures/training_curves.png`

Boxes are drawn with `tf.image.draw_bounding_boxes()` (`src/visualize.py`).

---

## 5. Deployment

| Artifact | Path / command |
|----------|----------------|
| TensorFlow SavedModel | `outputs/models/saved_model/` |
| Keras checkpoint | `outputs/models/mask_detector_final.keras` |
| TFLite (FP16 quantized) | `outputs/models/mask_detector_fp16.tflite` |
| OpenCV inference | `app/inference.py` → `MaskDetectorInference` |
| Streamlit app | `streamlit run app/streamlit_app.py` |

TFLite export uses `tf.lite.Optimize.DEFAULT` + float16 (`src/export_tflite.py`).

---

## 6. Discussion & limitations

- **Class imbalance:** `mask_weared_incorrect` is rare (~3% of boxes); AP for this class is typically lowest. Class-weighted loss or focal loss would help.  
- **Crowded scenes:** images with ≫15 faces truncate smaller boxes; a true SSD/YOLO multi-scale head would scale better.  
- **Global pooled head:** Path A’s GAP + dense heads are assignment-appropriate but weaker at precise localization than anchor/grid detectors.  
- **CPU training:** defaults favor frozen-backbone training for reasonable wall-clock on CPU.

---

## 7. How to reproduce

```bash
pip install -r requirements.txt
python scripts/download_dataset.py
python -m src.train --epochs 20
python -m src.evaluate --split test --num-viz 10
python -m src.export_tflite
streamlit run app/streamlit_app.py
```

Or: `python scripts/run_pipeline.py --epochs 12`

---

## 8. Assignment checklist

- [x] Load & parse Pascal VOC XML → TensorFlow format  
- [x] Resize images uniformly (224×224)  
- [x] Encode bounding boxes + class labels  
- [x] Train / val / test split  
- [x] Pretrained MobileNetV2 feature extractor  
- [x] Custom regression head (boxes)  
- [x] Custom classification head (classes)  
- [x] Combined loss (MSE + Categorical CE)  
- [x] `model.fit()` via custom `train_step`  
- [x] Learning-rate schedule (warmup cosine)  
- [x] Augmentation: flip, rotate, color jitter  
- [x] mAP @ IoU=0.5  
- [x] Precision / Recall / F1 per class  
- [x] Overlay boxes on 10 random test images (`tf.image.draw_bounding_boxes`)  
- [x] OpenCV + TensorFlow SavedModel inference  
- [x] Streamlit web app  
- [x] TFLite quantization  
