"""Data loading and preprocessing for psoriasis patch images."""

import os

import numpy as np
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

from . import config


def _load_class(directory: str, label: int) -> tuple[list, list]:
    images, labels = [], []
    for filename in os.listdir(directory):
        path = os.path.join(directory, filename)
        image = Image.open(path).convert("RGB").resize((config.IMG_SIZE, config.IMG_SIZE))
        images.append(np.array(image))
        labels.append(label)
    return images, labels


def load_dataset(disease_dir: str = config.DISEASE_DIR, normal_dir: str = config.NORMAL_DIR):
    """Load disease (label 0) and normal (label 1) patches into arrays.

    Images are preprocessed with MobileNetV2's preprocess_input so the input
    distribution matches what the base model expects. The original notebook
    imported VGG16's preprocess_input but never actually applied it.
    """
    disease_images, disease_labels = _load_class(disease_dir, 0)
    normal_images, normal_labels = _load_class(normal_dir, 1)

    data = np.array(disease_images + normal_images, dtype=np.float32)
    labels = np.array(disease_labels + normal_labels)
    data = preprocess_input(data)
    return data, labels
