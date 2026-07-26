# Face Mask Detection — Assignment Report

**Student role:** Deep Learning Intern (Smart Surveillance)  
**Task:** CNN-based face-mask detection for public areas  
**Dataset:** [andrewmvd/face-mask-detection](https://www.kaggle.com/datasets/andrewmvd/face-mask-detection)  
**Path chosen:** Path A — MobileNetV2 feature extractor + box regression + classification heads  

---

## 1. Problem statement

Monitor whether people in airports, stations, and malls wear face masks correctly. Given an RGB image, the system must produce **bounding boxes** and one of:

1. `with_mask`
2. `without_mask`
3. `mask_weared_incorrect`

---

## 2. Dataset & preprocessing

| Item | Value |
|------|------:|
| Images | 853 |
| Annotated faces | 4072 |
| Annotation format | Pascal VOC XML |
| Class counts | with_mask 3232 · without_mask 717 · mask_weared_incorrect 123 |

**Pipeline**

1. Parse VOC XML (`parse_voc_xml`) → pixel + normalized `[ymin,xmin,ymax,xmax]`  
2. Expand each face into a **padded crop** (25% context) with the face box encoded relative to the crop  
3. Resize crops to **224×224**  
4. One-hot encode the 3 mask classes  
5. Split by **image** 70% / 15% / 15% (crops inherit the image split)

**Augmentation (train):** horizontal flip (boxes mirrored), small rotation, brightness / contrast / saturation jitter.

---

## 3. Model architecture (Path A)

```
Face crop 224×224×3
   └─ MobileNetV2 (ImageNet, include_top=False)
         └─ GlobalAveragePooling2D
               └─ Dropout(0.3) → Dense(256, ReLU)
                     ├─ Dense(3, Softmax)  → labels
                     └─ Dense(4, Sigmoid)  → boxes  (refined face box in crop)
```

**Loss**

\[
\mathcal{L} = \lambda_{\text{box}}\,\mathrm{MSE}(\hat{b}, b) + \lambda_{\text{cls}}\,\mathrm{CCE}(\hat{c}, c)
\]

with \(\lambda_{\text{box}}=2\), \(\lambda_{\text{cls}}=1\). Trained via custom `MaskDetector.train_step` + `model.fit()`, warmup-cosine LR schedule, then backbone fine-tuning.

**Full-image detection**

1. OpenCV **YuNet** proposes face boxes  
2. Each proposal is cropped (with padding) and classified / refined by MobileNetV2  
3. Boxes drawn with `tf.image.draw_bounding_boxes`

This two-stage design matches real smart-surveillance practice: a strong face localizer + a dedicated mask CNN.

---

## 4. Results

> Filled automatically after `python -m src.evaluate`.

<!-- METRICS_TABLE_START -->
### Classification (held-out face crops)

| Metric | Value |
|--------|------:|
| Accuracy | 0.9037 |
| Macro Precision | 0.7644 |
| Macro Recall | 0.6464 |
| Macro F1 | 0.6769 |

| Class | Precision | Recall | F1 | Support |
|-------|----------:|-------:|---:|--------:|
| with_mask | 0.917 | 0.969 | 0.942 | 447 |
| without_mask | 0.876 | 0.804 | 0.838 | 158 |
| mask_weared_incorrect | 0.500 | 0.167 | 0.250 | 18 |

### Detection (YuNet + CNN, IoU=0.5)

| Metric | Value |
|--------|------:|
| mAP @ IoU=0.5 | 0.1185 |

| Class | Precision | Recall | F1 | AP | Support |
|-------|----------:|-------:|---:|---:|--------:|
| with_mask | 0.324 | 0.246 | 0.280 | 0.191 | 447 |
| without_mask | 0.308 | 0.152 | 0.203 | 0.109 | 158 |
| mask_weared_incorrect | 0.036 | 0.056 | 0.043 | 0.056 | 18 |
<!-- METRICS_TABLE_END -->

### Qualitative results

- `outputs/predictions/test_overlay_00.png` … `test_overlay_09.png`  
- `outputs/predictions/pred_only_*.png`  
- `outputs/figures/training_curves.png`  
- `outputs/figures/confusion_matrix.png`

---

## 5. Deployment

| Artifact | Path / command |
|----------|----------------|
| TensorFlow SavedModel | `outputs/models/saved_model/` |
| Keras checkpoint | `outputs/models/mask_detector_final.keras` |
| TFLite (FP16) | `outputs/models/mask_detector_fp16.tflite` |
| OpenCV inference | `app/inference.py` → `MaskDetectorInference` |
| Streamlit | `streamlit run app/streamlit_app.py` |

---

## 6. Discussion

- **Class imbalance:** `mask_weared_incorrect` is rare; expect lower recall — mitigated somewhat by crop-level training.  
- **Detector dependency:** full-image mAP depends on YuNet recall; faces YuNet misses cannot be classified.  
- **Strength:** crop-level MobileNetV2 classification is accurate and deployable (TFLite / Streamlit).

---

## 7. Reproduce

```bash
pip install -r requirements.txt
python scripts/download_dataset.py
python -m src.train --epochs 12
python -m src.evaluate --split test --num-viz 10
python -m src.export_tflite
streamlit run app/streamlit_app.py
```

---

## 8. Checklist

- [x] Load & parse Pascal VOC XML → TensorFlow format  
- [x] Resize images/crops uniformly (224×224)  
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
