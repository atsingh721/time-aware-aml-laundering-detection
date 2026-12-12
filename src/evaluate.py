"""Metrics and reproducible time split utilities."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)


def chronological_indices(times: pd.Series, train_fraction: float = .70,
                          validation_fraction: float = .15) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not 0 < train_fraction < 1 or not 0 < validation_fraction < 1 or train_fraction + validation_fraction >= 1:
        raise ValueError("Train and validation fractions must be positive and sum to less than one")
    if pd.api.types.is_datetime64_any_dtype(times):
        values = pd.to_datetime(times, errors="raise").astype("int64").to_numpy()
    else:
        values = pd.to_numeric(times, errors="raise").to_numpy()
    order = np.argsort(values, kind="stable")
    n = len(order)
    a, b = int(n * train_fraction), int(n * (train_fraction + validation_fraction))
    if min(a, b - a, n - b) == 0:
        raise ValueError("Not enough rows for nonempty train, validation, and test periods")
    return order[:a], order[a:b], order[b:]


def classification_metrics(y_true, probability, threshold: float = .5) -> dict:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probability, dtype=float)
    pred = p >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, p)) if np.unique(y).size == 2 else None,
        "pr_auc": float(average_precision_score(y, p)) if np.unique(y).size == 2 else None,
        "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "false_negative_rate": float(fn / (fn + tp)) if (fn + tp) else 0.0,
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "threshold": float(threshold),
        "n": int(len(y)),
        "positive_rate": float(y.mean()) if len(y) else None,
    }


def sequential_windows(indices: np.ndarray, n_windows: int = 5) -> list[np.ndarray]:
    if n_windows < 1:
        raise ValueError("n_windows must be at least one")
    return [x for x in np.array_split(np.asarray(indices), min(n_windows, len(indices))) if len(x)]
