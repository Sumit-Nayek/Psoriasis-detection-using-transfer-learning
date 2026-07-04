"""Confusion-matrix-derived classification metrics."""

from sklearn.metrics import auc, confusion_matrix, roc_curve


def confusion_metrics(y_true, y_pred) -> dict:
    """Return accuracy, misclassification rate, sensitivity, specificity,
    precision, and F1 computed from a binary confusion matrix.
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    accuracy = (tp + tn) / (tp + tn + fp + fn)
    sensitivity = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = (
        2 * (precision * sensitivity) / (precision + sensitivity)
        if (precision + sensitivity)
        else 0.0
    )

    return {
        "accuracy": accuracy,
        "misclassification": 1 - accuracy,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": precision,
        "f1": f1,
    }


def roc_auc_metrics(y_true, y_pred_proba):
    """Return (fpr, tpr, auc) for a set of predicted probabilities."""
    fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
    return fpr, tpr, auc(fpr, tpr)
