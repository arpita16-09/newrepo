# Face Mask Detection Assignment

CNN-based face-mask detector for public-area surveillance (MobileNetV2 Path A).

**Project:** [`face_mask_detection/`](face_mask_detection/)

```bash
cd face_mask_detection
pip install -r requirements.txt
python scripts/run_pipeline.py --epochs 12
streamlit run app/streamlit_app.py
```

- Dataset: [Kaggle — Face Mask Detection](https://www.kaggle.com/datasets/andrewmvd/face-mask-detection)
- Report: [`face_mask_detection/report/REPORT.md`](face_mask_detection/report/REPORT.md)
- Test overlays: `face_mask_detection/outputs/predictions/`
