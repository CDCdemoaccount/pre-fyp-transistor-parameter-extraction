from pathlib import Path
import json

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
SCALER_DIR = PROJECT_ROOT / "scaler"
MODEL_DIR = PROJECT_ROOT / "model"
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
VOLTAGE_GRID_PATH: Path = PROJECT_ROOT / general["VOLTAGE_CURVE_PATH"]
MODEL_PATH: Path = MODEL_DIR / general["MODEL"]