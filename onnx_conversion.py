from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


PACKING_DIR = Path(__file__).resolve().parent
VENV_DIR = PACKING_DIR / ".venv"
SOURCE_MODEL = PACKING_DIR / "student_distilled.keras"
OUTPUT_MODEL = PACKING_DIR / "student_distilled.onnx"
INPUT_SHAPE = (40, 8)
OUTPUT_SIZE = 8


def _packing_python() -> Path:
    if os.name == "nt":
        return VENV_DIR / "Scripts" / "python.exe"
    return VENV_DIR / "bin" / "python"


def _build_compatible_model():
    import tensorflow as tf
    from tensorflow.keras import layers, regularizers

    inputs = tf.keras.Input(shape=INPUT_SHAPE, name="iv_curves")
    values = layers.Conv1D(
        64,
        kernel_size=3,
        padding="same",
        activation="swish",
        kernel_regularizer=regularizers.L2(2e-3),
        name="conv1d",
    )(inputs)
    values = layers.LayerNormalization(
        axis=-1,
        epsilon=1e-3,
        name="layer_normalization",
    )(values)
    values = layers.Dense(32, activation="swish", name="dense")(values)
    values = layers.Bidirectional(
        layers.GRU(
            48,
            return_sequences=False,
            reset_after=True,
            kernel_regularizer=regularizers.L2(2e-3),
            name="rnn",
        ),
        name="bidirectional",
    )(values)
    values = layers.Dense(
        32,
        activation="swish",
        kernel_regularizer=regularizers.L2(2e-3),
        name="dense_1",
    )(values)
    outputs = layers.Dense(OUTPUT_SIZE, name="output")(values)
    return tf.keras.Model(inputs=inputs, outputs=outputs, name="student_distilled")


def convert_model() -> Path:
    import numpy as np
    import onnx
    import onnxruntime as ort
    import tensorflow as tf
    import tf2onnx

    if not SOURCE_MODEL.is_file():
        raise FileNotFoundError(f"Source Keras model not found: {SOURCE_MODEL}")

    model = _build_compatible_model()
    with tempfile.TemporaryDirectory() as temporary_directory:
        legacy_h5 = Path(temporary_directory) / "student_distilled.h5"
        shutil.copyfile(SOURCE_MODEL, legacy_h5)
        model.load_weights(legacy_h5)

        signature = (
            tf.TensorSpec((None, *INPUT_SHAPE), tf.float32, name="iv_curves"),
        )
        temporary_output = Path(temporary_directory) / OUTPUT_MODEL.name
        model_proto, _ = tf2onnx.convert.from_keras(
            model,
            input_signature=signature,
            opset=17,
            output_path=str(temporary_output),
        )
        onnx.checker.check_model(model_proto)

        runtime_session = ort.InferenceSession(
            str(temporary_output),
            providers=["CPUExecutionProvider"],
        )
        sample = np.random.default_rng(4080).normal(
            size=(2, *INPUT_SHAPE)
        ).astype(np.float32)
        expected = model(sample, training=False).numpy()
        input_name = runtime_session.get_inputs()[0].name
        actual = runtime_session.run(None, {input_name: sample})[0]
        if actual.shape != (2, OUTPUT_SIZE):
            raise RuntimeError(f"Unexpected ONNX output shape: {actual.shape}")
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)

        OUTPUT_MODEL.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(temporary_output, OUTPUT_MODEL)

    return OUTPUT_MODEL


def main() -> None:
    interpreter = _packing_python()
    if not interpreter.is_file():
        raise RuntimeError(
            f"Packing virtual environment not found at {VENV_DIR}. "
            "Create it with Python 3.10 and install the conversion requirements."
        )
    if Path(sys.prefix).resolve() != VENV_DIR.resolve():
        subprocess.run(
            [str(interpreter), str(Path(__file__).resolve())],
            check=True,
        )
        return

    result = convert_model()
    print(f"Converted and verified ONNX model: {result}")


if __name__ == "__main__":
    main()