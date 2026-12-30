from __future__ import annotations

import os
from pathlib import Path
from typing import Any
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np
import tensorflow as tf
import json
import math
import sys
import time

from datetime import datetime
from src.data_preparation import prepare_training_data
from src.label_transform import inverse_transform_labels
from src.models import build_callbacks, build_model, compile_model
from src.settings import (
    LABELS,
    LEARNING_RATE,
    MODEL_DIR,
    PARAMETER_DISPLAY,
    RANDOM_SEED,
    TRAINING_BATCH_SIZE,
    TRAINING_EPOCHS,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def write_training_record(model_name:str, configuration:dict, history, performance:dict, file_name:str):
    
    def _process_history(history) -> dict:

        def _sanitize_value(value: Any) -> Any:
            # Step 1: Check if the value is numeric but they are NaN or infinity, convert to None
            if isinstance(value, (int,float)):
                return None if math.isnan(value) or math.isinf(value) else value

            # Step 2: Check if numpy scaler
            if hasattr(value, "item"):
                val = value.item()
                if isinstance(val, float) and (math.isnan(value) or math.isinf(value)):
                    return None
                return val

            return value
        
        try:
            return {
                "epoch":list(getattr(history, "epoch", [])),
                "params": {
                    k: _sanitize_value(value)
                    for k, value in getattr(history, "params", {}).items()
                },
                "history": {
                    "metric": {
                        metric: [_sanitize_value(value) for value in values]
                        for metric, values in history.history.items()
                    },
                },
            }
            
        except Exception as exc:
            print(f"[WARNING] In {__name__}, function {sys._getframe().f_code.co_name}\n"
                  "There is an error in handling the model training history, so that the history record is bypassed\n"
                  f"Reference: {exc}")
            return None

    # Create the json payload
    payload = {
        "model_name":model_name,
        "history": _process_history(history),
        "configuration":configuration,
        "performance":performance,
    }

    # Handle the output path
    record_dir = Path(__file__).resolve().parent.parent / "training_record"
    record_dir.mkdir(parents=True, exist_ok=True)
    file_name = file_name + ".json" if not file_name.endswith(".json") else file_name
    output_path = record_dir / file_name

    # Write the output
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

def evaluate_model(
    model: tf.keras.Model,
    x_test: np.ndarray,
    y_test_scaled: np.ndarray,
    batch_size: int = TRAINING_BATCH_SIZE,
) -> list[dict[str, Any]]:
    """Report test errors in physical units after loading label inverse scalers."""
    if x_test.shape[0] == 0:
        raise ValueError("The held-out test set is empty.")

    start_time = time.perf_counter()
    prediction_scaled = model.predict(x_test, batch_size=batch_size, verbose=0)
    prediction = inverse_transform_labels(prediction_scaled, LABELS)
    truth = inverse_transform_labels(y_test_scaled, LABELS)
    elapsed_time = time.perf_counter() - start_time

    display_names = [PARAMETER_DISPLAY[name][0] for name in LABELS]
    width = max(len("Parameter"), *(len(name) for name in display_names))
    header = f"{'Parameter':<{width}} | {'Median abs error':>16} | {'Std dev of error':>16}"
    separator = "-" * len(header)

    # Part 1: After scaled
    print("=" * len(header))
    print("Held-out test set metrics")
    print("=" * len(header))
    print(header)
    print(separator)

    results: list[dict[str, Any]] = []
    for index, key in enumerate(LABELS):
        display_name, scale, offset = PARAMETER_DISPLAY[key]
        actual = (truth[:, index] + offset) * scale
        predicted = (prediction[:, index] + offset) * scale
        error = predicted - actual
        median_error = float(np.median(np.abs(error)))
        standard_deviation = float(np.std(error))
        print(f"{display_name:<{width}} | {median_error:16.3f} | {standard_deviation:16.3f}")
        results.append(
            {
                "label": key,
                "median_absolute_error": median_error,
                "error_standard_deviation": standard_deviation,
            }
        )
    results.append({"elapsed_time":elapsed_time})
    print("=" * len(header))
    print()

    # Part 2: Non-scaled for easy model comparison
    print("=" * len(header))
    print("Held-out test set metrics (Non-scaled)")
    print("=" * len(header))
    print(header)
    print(separator)

    for index, key in enumerate(LABELS):
        display_name, scale, offset = PARAMETER_DISPLAY[key]
        actual = (y_test_scaled[:, index] + offset) * scale
        predicted = (prediction_scaled[:, index] + offset) * scale
        error = predicted - actual
        median_error = float(np.median(np.abs(error)))
        standard_deviation = float(np.std(error))
        print(f"{display_name:<{width}} | {median_error:16.3f} | {standard_deviation:16.3f}")

    print("=" * len(header))
    print(f"Evaluation time: {elapsed_time:.4f} sec\n")
    return results

def evaluate_model_stright():
    model_path = str(input("Input the model path: ")).strip()
    model_path = PROJECT_ROOT / "models" / model_path
    tf.random.set_seed(RANDOM_SEED)
    data_path = None

    data = prepare_training_data(
        **({"data_path": data_path} if data_path is not None else {})
    )

    evaluate_model(tf.keras.models.load_model(model_path, compile=False),
                   data["x_test"], data["y_test"], TRAINING_BATCH_SIZE)


def run_training(
    data_path: str | Path | None = None,
    model_path: str | Path | None = None,
    epochs: int = TRAINING_EPOCHS,
    batch_size: int = TRAINING_BATCH_SIZE,
    verbose: int = 1,
    save_model: bool = False,
    print_summary: bool = True,
    circuit_training_set: dict = None,
    write_record: bool = True,
    training_record_model_name: str = "Default"
) -> tuple[tf.keras.Model, tf.keras.callbacks.History, list[dict[str, Any]]]:
    """Train the baseline model, save it, and evaluate on TEST_* devices."""

    if epochs <= 0 or batch_size <= 0:
        raise ValueError("epochs and batch_size must be positive.")
    
    tf.random.set_seed(RANDOM_SEED)

    data = prepare_training_data(
        **({"data_path": data_path} if data_path is not None else {})
    )

    model, model_configuration = build_model(n_targets=len(LABELS))
    compile_model(model, learning_rate=LEARNING_RATE)

    if print_summary:
        model.summary()

    callbacks, callbacks_configuration = build_callbacks()

    history = model.fit(
        data["x_train"],
        data["y_train"],
        validation_data=(data["x_val"], data["y_val"]),
        batch_size=batch_size,
        epochs=epochs,
        callbacks=callbacks,
        verbose=verbose,
    )

    if save_model:
        destination = Path(model_path) if model_path else MODEL_DIR / "model.keras"
        destination.parent.mkdir(parents=True, exist_ok=True)
        model.save(destination)
        print(f"Saved trained model to {destination}")

    metrics = evaluate_model(model, data["x_test"], data["y_test"], batch_size)
    
    if write_record:
        configuration = {
            "model_configuration":model_configuration,
            "callbacks_configuration":callbacks_configuration
        }

        output_file_name = "model_training_" + str(int(datetime.now().timestamp()))

        write_training_record(model_name=training_record_model_name,
                              configuration=configuration,
                              history=history,
                              performance=metrics,
                              file_name=output_file_name
                              )
    
    return model, history, metrics

def main() -> None:
    run_training()

if __name__ == "__main__":
    main()