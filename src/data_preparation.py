from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.settings import (
    FEATURE_COLUMNS,
    LABELS,
    MODEL_DIR,
    N_CHANNELS,
    N_POINTS,
    PROCESSED_DATA_PATH,
    RANDOM_SEED,
    TEST_ID_PREFIX,
    VALIDATION_FRACTION,
    VDS_VALUES,
    CURVE_NAMES,
    feature_column_names,
)

INPUT_SCALER_PATH = MODEL_DIR / "input_scaler.joblib"


def load_dataset(data_path: str | Path = PROCESSED_DATA_PATH) -> pd.DataFrame:
    """Load the cleaned Parquet dataset while preserving device IDs as strings."""
    path = Path(data_path)
    if not path.is_file():
        raise FileNotFoundError(f"Processed Parquet dataset not found: {path}")
    frame = pd.read_parquet(path, engine="pyarrow")
    required = {"ID", *FEATURE_COLUMNS, *LABELS}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Processed dataset is missing columns: {sorted(missing)}")
    frame["ID"] = frame["ID"].astype(str)
    if frame["ID"].duplicated().any():
        raise ValueError("Processed dataset contains duplicate device IDs.")
    scaled_labels = frame[list(LABELS)].to_numpy(dtype=np.float64)
    if not np.isfinite(scaled_labels).all():
        raise ValueError("Processed dataset contains non-finite scaled labels.")
    if np.any(np.abs(scaled_labels) > 1.0 + 1.0e-6):
        raise ValueError("Processed labels must be scaled to the range [-1, 1].")
    return frame


def load_device(
    device_id: str,
    data_path: str | Path = PROCESSED_DATA_PATH,
) -> pd.DataFrame:
    """Read one device row directly from Parquet, without loading the full dataset."""
    path = Path(data_path)
    if not path.is_file():
        raise FileNotFoundError(f"Processed Parquet dataset not found: {path}")
    columns = ["ID", *FEATURE_COLUMNS, *LABELS]
    matches = pd.read_parquet(
        path,
        columns=columns,
        filters=[("ID", "==", str(device_id))],
        engine="pyarrow",
    )
    if matches.empty:
        raise KeyError(f"Device ID not found in the processed dataset: {device_id}")
    return matches


def curves_to_sequence(
    frame: pd.DataFrame,
    n_points: int = N_POINTS,
) -> tuple[np.ndarray, np.ndarray]:
    """Create (N, 40, 8) curve tensors and scaled target matrices."""
    curve_columns = [
        feature_column_names(vds, curve, n_points)
        for vds in VDS_VALUES
        for curve in CURVE_NAMES
    ]
    missing = {name for group in curve_columns for name in group}.difference(frame.columns)
    missing.update(set(LABELS).difference(frame.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    curves = [
        frame[columns].to_numpy(dtype=np.float32)
        for columns in curve_columns
    ]
    x_seq = np.stack(curves, axis=-1)
    y_scaled = frame[list(LABELS)].to_numpy(dtype=np.float32)
    if x_seq.shape[1:] != (n_points, N_CHANNELS):
        raise ValueError(f"Unexpected curve tensor shape: {x_seq.shape}")
    if not np.isfinite(x_seq).all() or not np.isfinite(y_scaled).all():
        raise ValueError("Processed dataset contains non-finite feature or label values.")
    if np.any(np.abs(y_scaled) > 1.0 + 1.0e-6):
        raise ValueError("Processed labels must be scaled to the range [-1, 1].")
    return x_seq, y_scaled


def fit_transform_seq_scaler(
    x_seq: np.ndarray,
    scaler: StandardScaler | None = None,
    fit: bool = False,
) -> tuple[np.ndarray, StandardScaler]:
    """Standardize each curve channel/position using a training-only scaler."""
    values = np.asarray(x_seq, dtype=np.float32)
    if values.ndim != 3 or values.shape[1:] != (N_POINTS, N_CHANNELS):
        raise ValueError(f"Expected input shape (N, {N_POINTS}, {N_CHANNELS}).")
    if values.shape[0] == 0:
        raise ValueError("Cannot scale an empty input batch.")
    flat = values.reshape(values.shape[0], N_POINTS * N_CHANNELS)
    if fit:
        scaler = StandardScaler()
        scaled = scaler.fit_transform(flat)
    else:
        if scaler is None:
            raise ValueError("A fitted input scaler is required when fit=False.")
        scaled = scaler.transform(flat)
    return scaled.reshape(values.shape).astype(np.float32), scaler


def prepare_training_data(
    data_path: str | Path = PROCESSED_DATA_PATH,
    test_id_prefix: str = TEST_ID_PREFIX,
    validation_fraction: float = VALIDATION_FRACTION,
    random_seed: int = RANDOM_SEED,
    input_scaler_path: str | Path = INPUT_SCALER_PATH,
) -> dict[str, Any]:
    """Split the Parquet dataset, scale curve inputs, and return training arrays."""
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between zero and one.")
    frame = load_dataset(data_path)
    test_mask = frame["ID"].str.startswith(test_id_prefix)
    train_frame = frame.loc[~test_mask]
    test_frame = frame.loc[test_mask]
    if train_frame.empty or test_frame.empty:
        raise ValueError("Both training and TEST_* device rows are required.")

    x_train, y_train = curves_to_sequence(train_frame)
    x_test, y_test = curves_to_sequence(test_frame)
    x_train, x_val, y_train, y_val = train_test_split(
        x_train,
        y_train,
        test_size=validation_fraction,
        random_state=random_seed,
        shuffle=True,
    )

    x_train_scaled, scaler = fit_transform_seq_scaler(x_train, fit=True)
    x_val_scaled, _ = fit_transform_seq_scaler(x_val, scaler=scaler)
    x_test_scaled, _ = fit_transform_seq_scaler(x_test, scaler=scaler)

    scaler_path = Path(input_scaler_path)
    scaler_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, scaler_path)
    return {
        "x_train": x_train_scaled,
        "y_train": y_train,
        "x_val": x_val_scaled,
        "y_val": y_val,
        "x_test": x_test_scaled,
        "y_test": y_test,
        "test_ids": test_frame["ID"].to_numpy(),
        "input_scaler": scaler,
        "input_scaler_path": scaler_path,
        "n_points": N_POINTS,
        "n_channels": N_CHANNELS,
        "label_names": list(LABELS),
    }


def load_input_scaler(path: str | Path = INPUT_SCALER_PATH) -> StandardScaler:
    scaler_path = Path(path)
    if not scaler_path.is_file():
        raise FileNotFoundError(
            f"Input scaler not found: {scaler_path}. Run codes/training.py first."
        )
    scaler = joblib.load(scaler_path)
    if not isinstance(scaler, StandardScaler):
        raise TypeError(f"Unexpected input scaler type in {scaler_path}.")
    return scaler
