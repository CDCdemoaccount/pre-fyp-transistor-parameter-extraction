from __future__ import annotations

from pathlib import Path

import numpy as np


FP8_E4M3FN_LEVELS = np.array(
    [
        mantissa * 2.0**-9
        if exponent == 0
        else (1.0 + mantissa / 8.0) * 2.0 ** (exponent - 7)
        for exponent in range(16)
        for mantissa in range(7 if exponent == 15 else 8)
    ],
    dtype=np.float32,
)


def quantize_to_fp8_e4m3fn(values: np.ndarray) -> np.ndarray:
    """Round finite values to the nearest FP8 E4M3-FN level, retaining float32 storage."""
    values = np.asarray(values, dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("Model weights must contain only finite values.")
    magnitudes = np.abs(values)
    high = np.searchsorted(FP8_E4M3FN_LEVELS, magnitudes, side="left")
    high = np.clip(high, 0, len(FP8_E4M3FN_LEVELS) - 1)
    low = np.maximum(high - 1, 0)
    distance_low = magnitudes - FP8_E4M3FN_LEVELS[low]
    distance_high = FP8_E4M3FN_LEVELS[high] - magnitudes
    choose_high = distance_high < distance_low
    ties = distance_high == distance_low
    choose_high |= ties & ((high & 1) == 0)
    quantized = FP8_E4M3FN_LEVELS[np.where(choose_high, high, low)]
    return np.copysign(quantized, values).astype(np.float32)


def quantize_model(source_path: str | Path, output_path: str | Path) -> Path:
    """Save a Keras model with all weights rounded to FP8 E4M3-FN values."""
    import tensorflow as tf

    source = Path(source_path)
    if not source.is_file():
        raise FileNotFoundError(f"Model not found: {source}")
    model = tf.keras.models.load_model(source, compile=False)
    model.set_weights([quantize_to_fp8_e4m3fn(weight) for weight in model.get_weights()])
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    model.save(destination)
    print(f"Saved FP8-rounded model to {destination}")
    return destination
