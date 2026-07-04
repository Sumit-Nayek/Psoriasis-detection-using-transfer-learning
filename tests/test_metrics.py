"""Unit tests for confusion-matrix-derived metrics."""

import numpy as np

from src.metrics import confusion_metrics


def test_confusion_metrics_perfect_classifier():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 0, 1, 1])

    metrics = confusion_metrics(y_true, y_pred)

    assert metrics["accuracy"] == 1.0
    assert metrics["sensitivity"] == 1.0
    assert metrics["specificity"] == 1.0
    assert metrics["f1"] == 1.0


def test_confusion_metrics_all_wrong():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([1, 1, 0, 0])

    metrics = confusion_metrics(y_true, y_pred)

    assert metrics["accuracy"] == 0.0
    assert metrics["sensitivity"] == 0.0
    assert metrics["specificity"] == 0.0
