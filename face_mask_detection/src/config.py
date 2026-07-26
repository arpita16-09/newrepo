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

KAGGLE_DATASET = "andrewmvd/face-mask-detection"

# ---------------------------------------------------------------------------
# Classes (Pascal VOC label → index)
# ---------------------------------------------------------------------------
CLASS_NAMES = ("with_mask", "without_mask", "mask_weared_incorrect")
NUM_OBJECT_CLASSES = len(CLASS_NAMES)
# Extra "no_object" class used for empty / padded slots
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASS_NAMES)}
CLASS_TO_IDX["no_object"] = NUM_OBJECT_CLASSES
NUM_CLASSES = NUM_OBJECT_CLASSES + 1  # + background / no_object
IDX_TO_CLASS = {v: k for k, v in CLASS_TO_IDX.items()}

# Colors for visualization (RGB, 0–1 for tf.image.draw_bounding_boxes)
CLASS_COLORS = {
    "with_mask": (0.0, 0.8, 0.2),
    "without_mask": (0.9, 0.1, 0.1),
    "mask_weared_incorrect": (1.0, 0.75, 0.0),
    "no_object": (0.5, 0.5, 0.5),
}

# ---------------------------------------------------------------------------
# Model / data hyper-parameters
# ---------------------------------------------------------------------------
IMAGE_SIZE = 224
MAX_BOXES = 15  # covers ~95% of images; larger scenes keep biggest faces
BATCH_SIZE = 16
EPOCHS = 12
LEARNING_RATE = 1e-3
FINE_TUNE_LR = 1e-4
FINE_TUNE_EPOCHS = 3
BOX_LOSS_WEIGHT = 5.0
CLS_LOSS_WEIGHT = 1.0
CONF_THRESHOLD = 0.35
IOU_THRESHOLD = 0.5
SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Backbone: freeze most of MobileNetV2, fine-tune last blocks later
FREEZE_BACKBONE = True
UNFREEZE_TOP_LAYERS = 30
