from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import tensorflow as tf

from src.data_preparation import (
    curves_to_sequence,
    fit_transform_seq_scaler,
    load_device,
    load_input_scaler,
)
from src.label_transform import inverse_transform_labels
from src.settings import LABELS, MODEL_DIR, PARAMETER_DISPLAY


def main() -> None:
    device_id = input("Input device ID: ").strip()
    if not device_id:
        raise ValueError("A device ID is required.")
    if device_id.isdigit():
        device_id = device_id.zfill(5)
    frame = load_device(device_id)

    model_name = input("Input model filename in models/: ").strip()
    if not model_name or Path(model_name).name != model_name:
        raise ValueError("Enter a model filename located directly in models/.")
    model_path = MODEL_DIR / model_name
    if not model_path.is_file():
        raise FileNotFoundError(f"Model not found: {model_path}")

    start = time.perf_counter()
    input_scaler = load_input_scaler()
    model = tf.keras.models.load_model(model_path, compile=False)
    x_raw, y_scaled = curves_to_sequence(frame)
    x_scaled, _ = fit_transform_seq_scaler(x_raw, scaler=input_scaler)
    prediction_scaled = model.predict(x_scaled, verbose=0)
    prediction = inverse_transform_labels(prediction_scaled, LABELS)[0]
    truth = inverse_transform_labels(y_scaled, LABELS)[0]
    elapsed = time.perf_counter() - start

    display_names = [PARAMETER_DISPLAY[key][0] for key in LABELS]
    width = max(len("Parameter"), *(len(name) for name in display_names))
    print(f"\nInference results for ID: {device_id}")
    print(f"Model: {model_name}")
    print(
        f"{'Parameter':<{width}} | {'Predicted':>14} | "
        f"{'True value':>14} | {'Abs error (%)':>14}"
    )
    print("-" * (width + 55))
    for index, key in enumerate(LABELS):
        _, scale, offset = PARAMETER_DISPLAY[key]
        predicted_value = (float(prediction[index]) + offset) * scale
        true_value = (float(truth[index]) + offset) * scale
        relative_error = (
            abs(predicted_value - true_value) / abs(true_value) * 100.0
            if true_value != 0
            else float("nan")
        )
        print(
            f"{display_names[index]:<{width}} | {predicted_value:14.6g} | "
            f"{true_value:14.6g} | {relative_error:14.6g}"
        )
    print(f"Elapsed time: {elapsed:.4f} seconds")


if __name__ == "__main__":
    main()
