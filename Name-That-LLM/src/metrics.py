"""Evaluation helpers."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import balanced_accuracy_score, confusion_matrix


def balanced_accuracy(y_true, y_pred) -> float:
    return float(balanced_accuracy_score(y_true, y_pred))


def per_class_recall(y_true, y_pred, labels) -> dict[str, float]:
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    recalls = {}
    for i, label in enumerate(labels):
        denom = cm[i].sum()
        recalls[label] = float(cm[i, i] / denom) if denom else float("nan")
    return recalls


def mean_balanced_accuracy_from_recalls(recalls: dict[str, float]) -> float:
    vals = [v for v in recalls.values() if np.isfinite(v)]
    return float(np.mean(vals)) if vals else float("nan")
