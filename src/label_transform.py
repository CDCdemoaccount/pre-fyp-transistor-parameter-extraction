from __future__ import annotations

from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler

from src.settings import LABELS, LOG_LABELS, SCALER_DIR


def _log10(values: np.ndarray) -> np.ndarray:
    return np.log10(values)


def _pow10(values: np.ndarray) -> np.ndarray:
    return np.power(10.0, values)


def _as_column(values: np.ndarray) -> tuple[np.ndarray, tuple[int, ...]]:
    array = np.asarray(values, dtype=np.float64)
    original_shape = array.shape
    if array.ndim == 1:
        array = array.reshape(-1, 1)
    if array.ndim != 2 or array.shape[1] != 1:
        raise ValueError("A label scaler expects one label column.")
    if not np.isfinite(array).all():
        raise ValueError("Label values must all be finite.")
    return array, original_shape


def create_scaler(
    label_name: str,
    values: np.ndarray,
    scaler_dir: str | Path = SCALER_DIR,
) -> tuple[np.ndarray, str, Pipeline | MinMaxScaler]:
    """Fit, save, and apply the label scaler for one label column."""
    if label_name not in LABELS:
        raise ValueError(f"Unknown label {label_name!r}; expected one of {LABELS}.")
    column, original_shape = _as_column(values)
    if label_name in LOG_LABELS and np.any(column <= 0):
        raise ValueError(f"Label {label_name!r} must be strictly positive before log10.")

    if label_name in LOG_LABELS:
        scaler: Pipeline | MinMaxScaler = Pipeline(
            [
                (
                    "log10",
                    FunctionTransformer(
                        func=_log10,
                        inverse_func=_pow10,
                        validate=False,
                        check_inverse=False,
                    ),
                ),
                ("scale", MinMaxScaler(feature_range=(-1.0, 1.0))),
            ]
        )
    else:
        scaler = MinMaxScaler(feature_range=(-1.0, 1.0))
    transformed = scaler.fit_transform(column)

    destination = Path(scaler_dir)
    destination.mkdir(parents=True, exist_ok=True)
    scaler_path = destination / f"{label_name}.joblib"
    joblib.dump(scaler, scaler_path)
    return transformed.reshape(original_shape), str(scaler_path), scaler


def fit_transform_labels(
    values: np.ndarray,
    label_names: Sequence[str] = LABELS,
    scaler_dir: str | Path = SCALER_DIR,
) -> np.ndarray:
    """Fit one scaler per label and return the labels scaled to [-1, 1]."""
    labels = tuple(label_names)
    if not labels or any(label not in LABELS for label in labels):
        raise ValueError(f"Label names must be selected from {LABELS}.")
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != len(labels):
        raise ValueError("Label matrix width does not match label_names.")
    if not np.isfinite(matrix).all():
        raise ValueError("Label matrix contains non-finite values.")

    scaled = np.empty_like(matrix, dtype=np.float64)
    for index, label in enumerate(labels):
        scaled[:, index], _, _ = create_scaler(
            label, matrix[:, index], scaler_dir=scaler_dir
        )
    return scaled.astype(np.float32)


def transform_labels(
    values: np.ndarray,
    label_names: Sequence[str] = LABELS,
    scaler_dir: str | Path = SCALER_DIR,
) -> np.ndarray:
    """Apply existing per-label scalers to raw values."""
    labels = tuple(label_names)
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != len(labels):
        raise ValueError("Label matrix width does not match label_names.")
    scaled = np.empty_like(matrix, dtype=np.float64)
    for index, label in enumerate(labels):
        scaler_path = Path(scaler_dir) / f"{label}.joblib"
        scaler = joblib.load(scaler_path)
        scaled[:, index] = scaler.transform(matrix[:, [index]]).ravel()
    return scaled.astype(np.float32)


def inverse_transform(
    scaled_arr: np.ndarray,
    scaler: Pipeline | MinMaxScaler | None = None,
    label_name: str | None = None,
    scaler_dir: str | Path = SCALER_DIR,
) -> np.ndarray:
    """Invert a single label using a scaler object or its saved joblib file."""
    if scaler is None:
        if label_name is None:
            raise ValueError("Provide either a scaler or label_name.")
        if label_name.endswith(".joblib"):
            scaler_path = Path(scaler_dir) / label_name
        else:
            scaler_path = Path(scaler_dir) / f"{label_name}.joblib"
        scaler = joblib.load(scaler_path)

    values = np.asarray(scaled_arr, dtype=np.float64)
    original_shape = values.shape
    if values.ndim == 1:
        values = values.reshape(-1, 1)
    if values.ndim != 2 or values.shape[1] != 1:
        raise ValueError("A label scaler expects one scaled label column.")
    result = scaler.inverse_transform(values)
    return result.reshape(original_shape)


def inverse_transform_labels(
    scaled_values: np.ndarray,
    label_names: Sequence[str] = LABELS,
    scaler_dir: str | Path = SCALER_DIR,
) -> np.ndarray:
    """Load each label's joblib scaler and recover the raw physical values."""
    labels = tuple(label_names)
    matrix = np.asarray(scaled_values, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != len(labels):
        raise ValueError("Label matrix width does not match label_names.")
    restored = np.empty_like(matrix, dtype=np.float64)
    for index, label in enumerate(labels):
        restored[:, index] = inverse_transform(
            matrix[:, index],
            label_name=label,
            scaler_dir=scaler_dir,
        )
    return restored
