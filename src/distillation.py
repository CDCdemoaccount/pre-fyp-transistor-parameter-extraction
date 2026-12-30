from __future__ import annotations

import os
from pathlib import Path
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import tensorflow as tf

from src.data_preparation import prepare_training_data
from src.models import build_callbacks, build_model, compile_model
from datetime import datetime
from src.settings import (
    LABELS,
    LEARNING_RATE,
    MODEL_DIR,
    RANDOM_SEED,
    TRAINING_BATCH_SIZE,
    DISTILLATION_TRAINING,
    DISTILLATION_MODEL_ARCHITECTURE
)
from src.training import evaluate_model, write_training_record


def run_distillation(
    teacher_path: str | Path = MODEL_DIR / "model.keras",
    student_path: str | Path = MODEL_DIR / "student_distilled.keras",
    batch_size: int = TRAINING_BATCH_SIZE,
    print_model_summary: bool = True
) -> tuple[tf.keras.Model, tf.keras.callbacks.History, list[dict[str, Any]]]:
    """Train a smaller student against both scaled labels and teacher predictions."""

    epochs : int = int(DISTILLATION_TRAINING["epochs"])
    teacher_weight: float = float(DISTILLATION_TRAINING["teacher_weight"])

    if epochs <= 0 or batch_size <= 0:
        raise ValueError("epochs and batch_size must be positive.")
    if not 0.0 <= teacher_weight <= 1.0:
        raise ValueError("teacher_weight must be between zero and one.")
    teacher_file = Path(teacher_path)
    if not teacher_file.is_file():
        raise FileNotFoundError(f"Trained teacher model not found: {teacher_file}")

    tf.random.set_seed(RANDOM_SEED)

    data = prepare_training_data()

    teacher = tf.keras.models.load_model(teacher_file, compile=False)

    if tuple(teacher.input_shape[1:]) != (data["n_points"], data["n_channels"]):
        raise ValueError("Teacher input shape does not match the prepared curve tensor.")
    if int(teacher.output_shape[-1]) != len(LABELS):
        raise ValueError("Teacher output width does not match the configured label count.")

    teacher_train = teacher.predict(data["x_train"], batch_size=batch_size, verbose=0)
    teacher_val = teacher.predict(data["x_val"], batch_size=batch_size, verbose=0)

    train_targets = (
        (1.0 - teacher_weight) * data["y_train"] + teacher_weight * teacher_train
    )

    val_targets = (
        (1.0 - teacher_weight) * data["y_val"] + teacher_weight * teacher_val
    )

    student, model_configuration = build_model(
        n_points=data["n_points"],
        n_channels=data["n_channels"],
        n_targets=len(LABELS),
        hidden_units=(1024, 512),
        name="transistor_parameter_student",
        circuit_training_set=DISTILLATION_MODEL_ARCHITECTURE,
    )

    callbacks, callback_settings = build_callbacks() # Using the same callbacks with the original model
    configuration = {
        "Distillation_model_configuration":model_configuration,
        "Distillation_callback_configuration":callback_settings
    }

    if print_model_summary:
        student.summary()

    compile_model(student, learning_rate=LEARNING_RATE)
    teacher_parameter = teacher.count_params()
    student_parameter = student.count_params()
    compression_ratio = teacher_parameter / student_parameter

    print(f"Teacher parameters: {teacher_parameter}")
    print(f"Student parameter: {student_parameter}")
    print(f"Compression ratio: {compression_ratio:.2f}X")
    print(f"Teacher weight: {teacher_weight}")
    print(f"Distillation model configuration: {model_configuration}")
    print(f"Callbacks setting:\n {callback_settings}")

    history = student.fit(
        data["x_train"],
        train_targets,
        validation_data=(data["x_val"], val_targets),
        batch_size=batch_size,
        epochs=epochs,
        callbacks=callbacks, 
        verbose=1,
    )

    destination = Path(student_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    student.save(destination)
    print(f"Saved distilled student to {destination}")
    metrics = evaluate_model(student, data["x_test"], data["y_test"], batch_size)

    output_file_name = "model_distillation_" + str(int(datetime.now().timestamp()))
    write_training_record(model_name="Distilled_model", configuration=configuration,
                          history=history,performance=metrics,file_name=output_file_name)
    return student, history, metrics

def main() -> None:
    run_distillation()

if __name__ == "__main__":
    main()
