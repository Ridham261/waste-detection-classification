"""Project paths and shared constants."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Override with the WASTE_DATASET_DIR environment variable to use another folder.
DATASET_DIR = Path(
    os.environ.get(
        "WASTE_DATASET_DIR",
        ROOT / "dataset_recycling" / "Garbage classification" / "Garbage classification",
    )
)

DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
RULES_PATH = ROOT / "config" / "recycling_rules.json"

SPLITS_CSV = DATA_DIR / "splits.csv"
INSPECTION_CSV = DATA_DIR / "inspection_report.csv"
ANALYTICS_DB = DATA_DIR / "analytics.db"

# Alphabetical order. Every model uses this class index order.
CLASS_NAMES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]

MODEL_FILES = {
    "mobilenet_v2": MODELS_DIR / "mobilenet_v2.pt",
    "svm": MODELS_DIR / "svm.joblib",
    "random_forest": MODELS_DIR / "random_forest.joblib",
}
MODEL_LABELS = {
    "mobilenet_v2": "MobileNetV2 (deep learning)",
    "svm": "SVM (HOG + colour)",
    "random_forest": "Random Forest (HOG + colour)",
}

IMAGE_SIZE = 224
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SEED = 42
LOW_CONFIDENCE = 0.60
