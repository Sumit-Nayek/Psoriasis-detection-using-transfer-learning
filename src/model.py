"""Model builder for psoriasis vs. normal skin patch classification."""

from typing import Optional

import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2
from tensorflow.keras.layers import Dense, Dropout, Flatten
from tensorflow.keras.optimizers import AdamW

from . import config


def build_model(fine_tune_at: Optional[int] = None) -> tf.keras.Model:
    """Build a MobileNetV2 transfer-learning binary classifier.

    With fine_tune_at=None, the base is fully frozen (feature-extraction
    phase). Passing an integer unfreezes the top `fine_tune_at` layers of
    the base for a second fine-tuning phase, matching the two-phase
    training used for the published CAD-PsorNet result.
    """
    base_model = MobileNetV2(
        input_shape=config.INPUT_SHAPE,
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = fine_tune_at is not None
    if fine_tune_at is not None:
        for layer in base_model.layers[:-fine_tune_at]:
            layer.trainable = False

    model = Sequential([
        base_model,
        Flatten(),
        Dense(256, activation="relu"),
        Dropout(0.5),
        Dense(1, activation="sigmoid"),
    ])

    lr = config.FINE_TUNE_LR if fine_tune_at is not None else config.BASE_LR
    model.compile(
        optimizer=AdamW(learning_rate=lr),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model
