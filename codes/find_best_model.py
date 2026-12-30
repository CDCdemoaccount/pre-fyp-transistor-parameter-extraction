from __future__ import annotations

import os

# Suppress verbose TensorFlow logs and oneDNN notices before importing TensorFlow
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import tensorflow as tf
from tensorflow.keras import layers, regularizers
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"

# Dummy, please help to implement
x_train = None
y_train = None
x_val = None
y_val = None

def build_curve_gru_model(n_points: int = 40,n_targets: int = 8) -> tf.keras.Model:
    # Quick change ----------------------------------------------------------------------
    channels = 6
    activation = "gelu"
    # -----------------------------------------------------------------------------------

    # Create model ----------------------------------------------------------------------

    inputs = tf.keras.Input(shape=(n_points, channels), name="iv_curves")

    x = tf.keras.layers.Conv1D(
        64,
        kernel_size=3,
        padding="same",
        activation=activation,
        kernel_regularizer=regularizers.L2(2e-3),
    )(inputs)
    x = tf.keras.layers.LayerNormalization()(x)

    x = tf.keras.layers.Dense(64, activation=activation)(x)

    x = tf.keras.layers.Bidirectional(
        tf.keras.layers.RNN(
            tf.keras.layers.GRUCell(
                64,
                dropout=0.1,
                kernel_regularizer=regularizers.L2(2e-3),
            ),
            return_sequences=False,
        )
    )(x)

    x = tf.keras.layers.Dense(64,
                              kernel_regularizer=regularizers.L2(2e-3),
                              activation=activation)(x)
    outputs = tf.keras.layers.Dense(
        n_targets,
        activation="linear",
        name="params",
    )(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="Original model")
    # -----------------------------------------------------------------------------------

    # Compile ---------------------------------------------------------------------------
    optimizer = tf.keras.optimizers.Adam(learning_rate=1e-3)



    model.compile(
        optimizer=optimizer,
        loss="mse",
        metrics=[tf.keras.metrics.RootMeanSquaredError(name="rmse")],
    )

    # -----------------------------------------------------------------------------------

    return model

def train(model: tf.keras.Model, save: bool=False):
    # Callbacks--------------------------------------------------------------------------
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=18,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=6,
            min_lr=1.0e-6,
        ),
    ]

    # -----------------------------------------------------------------------------------
    history = model.fit(
        x_train,
        y_train,
        epochs=200,
        validation_data=(x_val, y_val),
        verbose=1,
        callbacks=callbacks,
    )
    # -----------------------------------------------------------------------------------
    if save:
        save_path = MODEL_DIR + "model.keras"

        if not MODEL_DIR.exists():
            MODEL_DIR.mkdir(parents=True, exist_ok=True)
        
        model.save(save_path)
    
    return history

def main():
    train(build_curve_gru_model())

if __name__ == "__name__":
    main()