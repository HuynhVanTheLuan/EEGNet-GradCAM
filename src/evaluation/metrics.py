"""Metrics computed over individual EEG windows."""

from collections.abc import Sequence

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix


def compute_window_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
) -> dict[str, float]:
    """Return binary seizure metrics, counting each window once.

    Class 1 is seizure and class 0 is non-seizure. Undefined
    sensitivity/specificity (no true examples of that class) are 0.0.
    """
    true = np.asarray(y_true)
    pred = np.asarray(y_pred)
    if true.ndim != 1 or pred.ndim != 1:
        raise ValueError("y_true and y_pred must be one-dimensional window labels")
    if true.size == 0 or pred.size == 0:
        raise ValueError("y_true and y_pred must not be empty")
    if true.shape != pred.shape:
        raise ValueError("y_true and y_pred must have the same number of windows")
    if not np.isin(true, (0, 1)).all() or not np.isin(pred, (0, 1)).all():
        raise ValueError("window labels must be binary: 0 or 1")

    tn, fp, fn, tp = confusion_matrix(true, pred, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    return {
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "f1": float(f1_score(true, pred, pos_label=1, zero_division=0)),
        "accuracy": float(accuracy_score(true, pred)),
    }
