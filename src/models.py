from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import tensorflow as tf
import sys
from tensorflow.keras import layers, regularizers
from src.settings import LEARNING_RATE, N_CHANNELS, N_POINTS, MODEL_DEFAULT_ARCHITECTURE, DEFAULT_CALLBACKS


def build_model(
    n_points: int = N_POINTS,
    n_channels: int = N_CHANNELS,
    n_targets: int = 8,
    hidden_units: tuple[int, int] = (2048, 2048),
    name: str = "transistor_parameter_extractor",
    circuit_training_set: dict = None,
) -> tf.keras.Model | dict:
    """Build the flatten -> Dense/LayerNorm -> Dense/LayerNorm -> output model."""
    if n_points <= 0 or n_channels <= 0 or n_targets <= 0:
        raise ValueError("Model input and output dimensions must be positive.")
    if len(hidden_units) != 2 or min(hidden_units) <= 0:
        raise ValueError("Exactly two positive hidden layer widths are required.")

    # Configuration_handlation ----------------------------------------------------------

    model_configuration: dict = circuit_training_set if circuit_training_set else MODEL_DEFAULT_ARCHITECTURE

    # -----------------------------------------------------------------------------------

    # Create model ----------------------------------------------------------------------
    print(model_configuration)

    inputs = tf.keras.Input(shape=(n_points, n_channels), name="iv_curves")

    try:
        x = tf.keras.layers.Conv1D(
            int(model_configuration["Conv1D"]["input"]),
            kernel_size=int(model_configuration["Conv1D"]["kernel_size"]),
            padding="same",
            activation=(model_configuration["Conv1D"]["activation"]),
            kernel_regularizer=regularizers.L2(2e-3),
        )(inputs)

        x = tf.keras.layers.LayerNormalization()(x)

        x = tf.keras.layers.Dense(int(model_configuration["Dense1"]["input"]), activation=model_configuration["Dense1"]["activation"])(x)

        x = tf.keras.layers.Bidirectional(
            tf.keras.layers.RNN(
                tf.keras.layers.GRUCell(
                    int(model_configuration["GRU"]["input"]),
                    dropout=int(model_configuration["GRU"]["dropout"]),
                    kernel_regularizer=regularizers.L2(2e-3),
                ),
                return_sequences=False,
            )
        )(x)

        x = tf.keras.layers.Dense(int(model_configuration["Dense2"]["input"]),
                                kernel_regularizer=regularizers.L2(2e-3),
                                activation=model_configuration["Dense2"]["activation"])(x)
        
        outputs = tf.keras.layers.Dense(
            n_targets,
            activation=model_configuration["output"]["activation"],
            name="output",
        )(x)

    except Exception as exc:
        if circuit_training_set:
            print(f"[WARNING] In {__name__}, function {sys._getframe().f_code.co_name}\n. You are using self define configuration but there is an error.")
            print(f"Reference: {exc}\n"
                "The error leading to fall back to normal configuration")
            return build_model()
        else:
            print(f"[Error] In {__name__}, function {sys._getframe().f_code.co_name}.")
            print("The default configuration contains problem leading to the program ended.")
            print(f"Reference: {exc}")
            exit(0)
    # -----------------------------------------------------------------------------------
    
    return tf.keras.Model(inputs=inputs, outputs=outputs, name=name), model_configuration

def compile_model(
    model: tf.keras.Model,
    learning_rate: float = LEARNING_RATE,
) -> tf.keras.Model:
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive.")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.Huber(),
        metrics=[tf.keras.metrics.RootMeanSquaredError(name="rmse")],
    )
    return model

def build_callbacks(config: dict = None) -> list[tf.keras.callbacks.Callback] | dict:

    callback_configuration: dict = config if config else DEFAULT_CALLBACKS

    try:
        callback = [
            tf.keras.callbacks.EarlyStopping(
                monitor=callback_configuration["early_stopping"]["monitor"],
                patience=int(callback_configuration["early_stopping"]["patience"]),
                restore_best_weights=bool(callback_configuration["early_stopping"]["restore_best_weights"]),
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor=callback_configuration["reduce_lr"]["monitor"],
                factor=float(callback_configuration["reduce_lr"]["factor"]),
                patience=int(callback_configuration["reduce_lr"]["patience"]),
                min_lr=float(callback_configuration["reduce_lr"]["min_lr"]),
            ),
        ]
    except Exception as exc:
        if config:
            print(f"[WARNING] In {__name__}, function {sys._getframe().f_code.co_name}\nThe input config contains problem leading to the program falls back to default configuration")
            print(f"Reference: {exc}")
            return build_callbacks()
        else:
            print(f"[Error] In {__name__}, function {sys._getframe().f_code.co_name}, the default callback configuration contains problem.")
            print("The program ended due to the error.\n"
                  f"Reference: {exc}")
            exit(1)

    return callback, callback_configuration