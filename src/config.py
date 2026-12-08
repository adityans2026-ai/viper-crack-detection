"""Central configuration constants for the VIPER crack detection module.

All tunable values live here so training, evaluation, inference, and the
Streamlit UI share identical settings.
"""

from pathlib import Path

# Project root directory (one level above src/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Core paths (prepared split stored outside OneDrive; model/outputs in project)
DATA_DIR = "C:/datasets/viper_split"
MODEL_PATH = "models/best_model.pt"
OUTPUT_DIR = "outputs"
THRESHOLD_PATH = "outputs/threshold.json"
HISTORY_PATH = "outputs/history.json"
METRICS_PATH = "outputs/metrics.json"

# Supported image extensions (case-insensitive check used by loaders)
SUPPORTED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")

# Class order: crack=0, no_crack=1 (matches alphabetical folder order)
# Stored inside model checkpoints so inference never guesses class indices.
CLASS_NAMES = ["crack", "no_crack"]

# SDNET2018 surface codes and folder-to-class mapping (Assumptions A2 and A3)
SDNET_SURFACES = ("D", "P", "W")
SDNET_FOLDER_MAP = {
    "CD": "crack",
    "CP": "crack",
    "CW": "crack",
    "UD": "no_crack",
    "UP": "no_crack",
    "UW": "no_crack",
}

# Dataset split ratios: train, validation, test
SPLIT_RATIOS = (0.70, 0.15, 0.15)

# Group-ID regex for SDNET2018 source-photo grouping (Assumption A3).
# Matches stems up to the first '-' or '_' (for example "7001-115" -> "7001",
# and multi-separator sub-patches like "7107-100_2" -> "7107").
# Final group_id is "<surface>/<photo_id>" (e.g., "D/7001", "P/001", "W/7069"),
# excluding the CD/UD class folder so cracked and uncracked patches from the
# same source photo stay in the same split.
GROUP_ID_PATTERN = r"^(?P<photo_id>[^-_]+)[-_].+$"

# Preprocessing and image normalization (standard ImageNet statistics)
IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
USE_CLAHE = False  # Optional lightness contrast enhancement; off by default

# DataLoader and reproducibility settings
BATCH_SIZE = 32
NUM_WORKERS = 0  # Keep 0 on Windows to avoid multiprocessing issues
SEED = 42

# Two-phase transfer learning hyperparameters
HEAD_EPOCHS = 3
FINETUNE_EPOCHS = 12
HEAD_LR = 1e-3
FINETUNE_LR = 1e-4
WEIGHT_DECAY = 1e-4
EARLY_STOP_PATIENCE = 4

# Decision threshold and validation recall target
CRACK_THRESHOLD = 0.5
TARGET_VAL_RECALL = 0.95

# Mandatory prototype status notice (shown in README, metrics, and UI banner)
STATUS_BANNER = (
    "Working prototype trained on generic concrete-crack images (SDNET2018). "
    "Not validated for real-world pipe inspection."
)
