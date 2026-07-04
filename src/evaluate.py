"""Evaluate a saved model checkpoint on a held-out image set.

Usage:
    python -m src.evaluate model.keras --disease-dir data/disease_with_online_data --normal-dir data/normal
"""

import argparse

import tensorflow as tf

from . import config
from .data import load_dataset
from .metrics import confusion_metrics, roc_auc_metrics


def main(model_path: str, disease_dir: str, normal_dir: str) -> None:
    model = tf.keras.models.load_model(model_path)
    data, labels = load_dataset(disease_dir, normal_dir)

    probabilities = model.predict(data).ravel()
    predictions = (probabilities >= 0.5).astype(int)

    metrics = confusion_metrics(labels, predictions)
    _, _, roc_auc = roc_auc_metrics(labels, probabilities)
    print({**metrics, "roc_auc": roc_auc})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model_path")
    parser.add_argument("--disease-dir", default=config.DISEASE_DIR)
    parser.add_argument("--normal-dir", default=config.NORMAL_DIR)
    args = parser.parse_args()
    main(args.model_path, args.disease_dir, args.normal_dir)
