"""Central configuration and physical schemas for Set 12: Early Filter Backwash Prediction."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
FEATURE_STORE_DIR = ROOT_DIR / "feature_store"
MODELS_DIR = ROOT_DIR / "models"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
REPORTS_DIR = ROOT_DIR / "reports"

ID_COLUMN = "record_id"
TARGET_COLUMN = "early_backwash_required"

BASE_FEATURES = [
    "inlet_turbidity",
    "differential_pressure",
    "flow_rate",
    "hours_since_backwash",
    "filter_media_age",
    "water_temperature",
    "chemical_dose_efficiency",
    "heavy_rain_alert",
]

FEATURE_RANGES = {
    "inlet_turbidity": (1.0, 100.0),
    "differential_pressure": (0.1, 2.0),
    "flow_rate": (20.0, 150.0),
    "hours_since_backwash": (1.0, 72.0),
    "filter_media_age": (1.0, 36.0),
    "water_temperature": (15.0, 38.0),
    "chemical_dose_efficiency": (40.0, 100.0),
    "heavy_rain_alert": (0.0, 1.0),
}

INTEGER_FEATURES = {"hours_since_backwash", "filter_media_age"}
BINARY_FEATURES = {"heavy_rain_alert"}

SPLIT_SEED = 21
V1_SEED = 42
V2_SEED = 43
V1_N = 800
V2_N = 400
