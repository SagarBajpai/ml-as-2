"""Central configuration for the Dry Bean classification project.

Every path, column name and reproducibility constant lives here so that the
training pipeline and the Streamlit app share exactly the same definitions.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths (all resolved relative to the repository root)
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent

RAW_DATA_PATH = ROOT_DIR / "data" / "DryBeanDataset" / "Dry_Bean_Dataset.xlsx"
MODEL_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"
TEST_DATA_PATH = ROOT_DIR / "test_data.csv"

# ---------------------------------------------------------------------------
# Data schema
# ---------------------------------------------------------------------------
TARGET_COLUMN = "Class"

# 16 morphological attributes of the Dry Bean dataset (exact original names).
FEATURE_COLUMNS = [
    "Area",
    "Perimeter",
    "MajorAxisLength",
    "MinorAxisLength",
    "AspectRation",
    "Eccentricity",
    "ConvexArea",
    "EquivDiameter",
    "Extent",
    "Solidity",
    "roundness",
    "Compactness",
    "ShapeFactor1",
    "ShapeFactor2",
    "ShapeFactor3",
    "ShapeFactor4",
]

# ---------------------------------------------------------------------------
# Reproducibility / evaluation settings
# ---------------------------------------------------------------------------
RANDOM_SEED = 42
TEST_SIZE = 0.30          # stratified hold-out used for test_data.csv
CV_FOLDS = 3              # inner cross-validation folds for hyperparameter search

# Metrics requested by the assignment, in display order
METRIC_NAMES = ["Accuracy", "AUC", "Precision", "Recall", "F1", "MCC"]
