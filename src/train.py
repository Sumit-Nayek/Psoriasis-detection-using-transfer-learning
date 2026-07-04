"""Stratified k-fold cross-validated training entrypoint.

Usage:
    python -m src.train --disease-dir data/disease_with_online_data --normal-dir data/normal
"""

import argparse

from scikeras.wrappers import KerasClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score

from . import config
from .data import load_dataset
from .metrics import confusion_metrics
from .model import build_model


def main(disease_dir: str = config.DISEASE_DIR, normal_dir: str = config.NORMAL_DIR) -> None:
    data, labels = load_dataset(disease_dir, normal_dir)

    classifier = KerasClassifier(
        model=build_model,
        epochs=config.BASE_EPOCHS,
        batch_size=config.BATCH_SIZE,
        verbose=0,
    )
    cv = StratifiedKFold(n_splits=config.N_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)

    accuracy_scores = cross_val_score(classifier, data, labels, cv=cv, scoring="accuracy")
    roc_auc_scores = cross_val_score(classifier, data, labels, cv=cv, scoring="roc_auc")
    print(f"Accuracy: {accuracy_scores.mean():.4f} +/- {accuracy_scores.std():.4f}")
    print(f"ROC-AUC:  {roc_auc_scores.mean():.4f} +/- {roc_auc_scores.std():.4f}")

    y_pred = cross_val_predict(classifier, data, labels, cv=cv)
    print(confusion_metrics(labels, y_pred))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--disease-dir", default=config.DISEASE_DIR)
    parser.add_argument("--normal-dir", default=config.NORMAL_DIR)
    args = parser.parse_args()
    main(args.disease_dir, args.normal_dir)
