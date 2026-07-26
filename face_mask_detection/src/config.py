"""Central configuration for the Face Mask Detection assignment."""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
IMAGES_DIR = RAW_DIR / "images"
ANNOTATIONS_DIR = RAW_DIR / "annotations"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
MODELS_DIR = OUTPUTS_DIR / "models"
FIGURES_DIR = OUTPUTS_DIR / "figures"
PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"
METRICS_DIR = OUTPUTS_DIR / "metrics"
SPLITS_PATH = DATA_DIR / "splits.json"
CROPS_INDEX_PATH = DATA_DIR / "crops_index.json"

KAGGLE_DATASET = "andrewmvd/face-mask-detection"

# ---------------------------------------------------------------------------
# Classes
# ---------------------------------------------------------------------------
CLASS_NAMES = ("with_mask", "without_mask", "mask_weared_incorrect")
NUM_CLASSES = len(CLASS_NAMES)
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS = {v: k for k, v in CLASS_TO_IDX.items()}

CLASS_COLORS = {
    "with_mask": (0.0, 0.8, 0.2),
    "without_mask": (0.9, 0.1, 0.1),
    "mask_weared_incorrect": (1.0, 0.75, 0.0),
}

# ---------------------------------------------------------------------------
# Model / data hyper-parameters
# ---------------------------------------------------------------------------
IMAGE_SIZE = 224
# Context padding around each face crop (fraction of box size)
CROP_PAD = 0.25
BATCH_SIZE = 32
EPOCHS = 12
LEARNING_RATE = 1e-3
FINE_TUNE_LR = 1e-5
FINE_TUNE_EPOCHS = 4
BOX_LOSS_WEIGHT = 2.0
CLS_LOSS_WEIGHT = 1.0
CONF_THRESHOLD = 0.50
IOU_THRESHOLD = 0.5
SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

FREEZE_BACKBONE = True
UNFREEZE_TOP_LAYERS = 30

# OpenCV YuNet face detector (downloaded on first use)
YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
YUNET_PATH = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
YUNET_SCORE_THRESHOLD = 0.6
YUNET_NMS_THRESHOLD = 0.3
