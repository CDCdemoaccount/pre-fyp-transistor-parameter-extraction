from pathlib import Path
import json

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_PATH = DATA_DIR / "processed.parquet"
SCALER_DIR = PROJECT_ROOT / "scaler"
MODEL_DIR = PROJECT_ROOT / "models"
VOLTAGE_GRID_PATH = DATA_DIR / "default_voltage_curve.npy"
CONFIG_DOCUMENT = PROJECT_ROOT / "config" / "config.json"

cfg = None #dummy

with open(CONFIG_DOCUMENT,mode="r",encoding="utf-8") as f:
    cfg = json.load(f) #Type should be dict

#General configuration
general : dict = cfg["general"]
VDS_VALUES : tuple = tuple(general["VDS_VALUES"])
CURVE_NAMES : tuple = tuple(general["CURVE_NAMES"])
N_POINTS : int = int(general["N_POINTS"])
CURRENT_FLOOR : float = float(general["CURRENT_FLOOR"])
N_CHANNELS : int = len(VDS_VALUES) * len(CURVE_NAMES)
LABELS : tuple = tuple(general["LABELS"])
LOG_LABELS : tuple = tuple(general["LOG_LABELS"])
TEST_ID_PREFIX : tuple = tuple(general["TEST_ID_PREFIX"])

# Model training related
model_training : dict = cfg["model_training"]
VALIDATION_FRACTION : float = float(model_training["VALIDATION_FRACTION"])
RANDOM_SEED : int = int(model_training["RANDOM_SEED"])
TRAINING_BATCH_SIZE : int = int(model_training["TRAINING_BATCH_SIZE"])
TRAINING_EPOCHS : int = int(model_training["TRAINING_EPOCHS"])
LEARNING_RATE : float = float(model_training["LEARNING_RATE"])
EARLY_STOPPING_PATIENCE : int = int(model_training["EARLY_STOPPING_PATIENCE"])

# Parameter display in the model evaluation and final output
PARAMETER_DISPLAY = cfg["parameter_display"]

# Neural network training related
MODEL_DEFAULT_ARCHITECTURE: dict = cfg["model_default_architecture"]
DEFAULT_CALLBACKS: dict = cfg["model_callbacks"]

# Distillation
DISTILLATION_TRAINING : dict = cfg["distillation_training"]
DISTILLATION_MODEL_ARCHITECTURE = cfg["distillation_model_architecture"]

def feature_column_names(vds: str, curve: str, n_points: int = N_POINTS) -> list[str]:
    return [f"{curve}_{vds}_{index}" for index in range(1, n_points + 1)]

FEATURE_COLUMNS = [
    column
    for vds in VDS_VALUES
    for curve in CURVE_NAMES
    for column in feature_column_names(vds, curve)
]