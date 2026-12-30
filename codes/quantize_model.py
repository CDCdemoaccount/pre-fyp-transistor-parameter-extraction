from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import tensorflow as tf

from src.data_preparation import prepare_training_data
from src.quantization import quantize_model
from src.settings import MODEL_DIR, TRAINING_BATCH_SIZE
from src.training import evaluate_model


def main() -> None:
    teacher_path = MODEL_DIR / "model.keras"
    student_path = MODEL_DIR / "student_distilled.keras"
    quantized_path = MODEL_DIR / "student_distilled_fp8.keras"
    quantize_model(student_path, quantized_path)

    data = prepare_training_data()
    for model_path, label in (
        (teacher_path, "Baseline model"),
        (student_path, "Distilled model"),
        (quantized_path, "FP8 E4M3-FN model"),
    ):
        if not model_path.is_file():
            raise FileNotFoundError(f"{label} not found: {model_path}")
        model = tf.keras.models.load_model(model_path, compile=False)
        print(f"\nEvaluating {label}:")
        evaluate_model(
            model,
            data["x_test"],
            data["y_test"],
            batch_size=TRAINING_BATCH_SIZE,
        )


if __name__ == "__main__":
    main()
