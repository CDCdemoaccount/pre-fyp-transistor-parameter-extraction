from __future__ import annotations

import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from src.settings import FEATURE_COLUMNS, LABELS, PROCESSED_DATA_PATH
import json

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

target_id = "00005"

headers = pd.read_parquet(PROCESSED_DATA_PATH).columns.tolist()
# print(headers)
# print(LABELS)

# Query vector
id_01v_query_vector = [header for header in FEATURE_COLUMNS if header.startswith("Id_0.1V")]
id_10v_query_vector = [header for header in FEATURE_COLUMNS if header.startswith("Id_1.0V")]

# Get 0.1V I_d value
id_01v_df = pd.read_parquet(
    PROCESSED_DATA_PATH,
    columns=id_01v_query_vector,
    filters=[("ID", "=", target_id)],
)

id_01v = [float(id_01v_df[col]) for col in id_01v_query_vector]


# Get 1.0V I_d value 
id_10v_df = pd.read_parquet(
    PROCESSED_DATA_PATH,
    columns=id_10v_query_vector,
    filters=[("ID", "=", target_id)],
)

id_10v = [float(id_10v_df[idx]) for idx in id_10v_query_vector]

# Get labels
labels_df = pd.read_parquet(
    PROCESSED_DATA_PATH,
    columns=LABELS,
    filters=[("ID", "=", target_id)],
)

# Pack the output
output = {
    "id_0.1v":id_01v,
    "id_1.0v":id_10v
}

for l in LABELS:
    output[l] = float(labels_df[l])

print(output)