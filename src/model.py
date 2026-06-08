# ============================================================
# CNN Model Architecture
# File: src/model.py
# ============================================================

import tensorflow as tf
from tensorflow.keras import layers, models, optimizers


def build_model(input_shape=(64, 64, 1), num_classes=10):
    """
    Deep CNN for hand gesture classification.

    Architecture
    ------------
    Block 1  : Conv(32) → BN → ReLU → Conv(32) → BN → ReLU → MaxPool → Dropout(0.25)
    Block 2  : Conv(64) → BN → ReLU → Conv(64) → BN → ReLU → MaxPool → Dropout(0.25)
    Block 3  : Conv(128)→ BN → ReLU → Conv(128)→ BN → ReLU → MaxPool → Dropout(0.25)
    Head     : Flatten → Dense(512) → BN → ReLU → Dropout(0.5) → Dense(num_classes, softmax)

    Key design choices
    ------------------
    Conv2D           – learns local spatial features (edges, curves, textures)
    BatchNormalization – normalises layer inputs → faster, more stable training
    MaxPooling       – downsamples, gives translation invariance
    Dropout          – randomly zeroes neurons to prevent overfitting
    Softmax output   – probability distribution across all classes
    """
    inputs = layers.Input(shape=input_shape)

    # ── Block 1 ─────────────────────────────────────────────
    x = layers.Conv2D(32, (3, 3), padding="same")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(32, (3, 3), padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)

    # ── Block 2 ─────────────────────────────────────────────
    x = layers.Conv2D(64, (3, 3), padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(64, (3, 3), padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)

    # ── Block 3 ─────────────────────────────────────────────
    x = layers.Conv2D(128, (3, 3), padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(128, (3, 3), padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)

    # ── Classification Head ──────────────────────────────────
    x = layers.Flatten()(x)
    x = layers.Dense(512)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.5)(x)

    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs, name="HandGestureCNN")
    return model


def compile_model(model, learning_rate=1e-3):
    """Compile with Adam optimiser + categorical crossentropy loss."""
    model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model
