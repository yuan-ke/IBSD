"""Performance and robustness metrics for paired binary experiments."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from numpy.typing import ArrayLike
from sklearn.metrics import (
    balanced_accuracy_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)


def binary_metrics(
    y_true: ArrayLike, probability_positive: ArrayLike, *, threshold: float = 0.5
) -> dict[str, float]:
    """Compute prespecified discrimination and calibration outcomes."""

    target = np.asarray(y_true)
    probability = np.asarray(probability_positive, dtype=np.float64)
    if target.ndim != 1 or probability.shape != target.shape:
        raise ValueError("y_true and probability_positive must be matching vectors")
    if np.unique(target).size != 2:
        raise ValueError("y_true must contain exactly two classes")
    if not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1)):
        raise ValueError("probabilities must be finite and lie in [0, 1]")
    clipped = np.clip(probability, 1e-15, 1.0 - 1e-15)
    predicted = (probability > threshold).astype(np.int64)
    return {
        "balanced_accuracy": float(balanced_accuracy_score(target, predicted)),
        "roc_auc": float(roc_auc_score(target, probability)),
        "log_loss": float(log_loss(target, np.column_stack((1 - clipped, clipped)), labels=[0, 1])),
        "brier_score": float(brier_score_loss(target, probability)),
    }


def robustness_summary(
    balanced_accuracy_by_condition: Mapping[str, float],
    severity_by_condition: Mapping[str, float],
) -> dict[str, float]:
    """Return worst-condition accuracy and trapezoidal accuracy-versus-severity AUC."""

    if set(balanced_accuracy_by_condition) != set(severity_by_condition):
        raise ValueError("accuracy and severity mappings must have identical conditions")
    ordered = sorted(severity_by_condition, key=severity_by_condition.get)
    severity = np.asarray([severity_by_condition[name] for name in ordered], dtype=float)
    accuracy = np.asarray([balanced_accuracy_by_condition[name] for name in ordered], dtype=float)
    if not np.isfinite(severity).all() or not np.isfinite(accuracy).all():
        raise ValueError("severity and accuracy values must be finite")
    span = float(severity[-1] - severity[0]) if severity.size > 1 else 0.0
    auc = float(np.trapezoid(accuracy, severity) / span) if span > 0 else float(accuracy[0])
    return {"worst_balanced_accuracy": float(np.min(accuracy)), "robustness_auc": auc}


def perturbation_summary(
    balanced_accuracy_by_condition: Mapping[str, float], *, clean_condition: str = "clean"
) -> dict[str, float]:
    """Summarize accuracy across qualitatively distinct perturbation conditions."""

    if clean_condition not in balanced_accuracy_by_condition:
        raise ValueError("clean_condition must occur in the accuracy mapping")
    if len(balanced_accuracy_by_condition) < 2:
        raise ValueError("at least one perturbed condition is required")
    accuracy = np.asarray(list(balanced_accuracy_by_condition.values()), dtype=float)
    if not np.isfinite(accuracy).all():
        raise ValueError("accuracy values must be finite")
    clean = float(balanced_accuracy_by_condition[clean_condition])
    perturbed = np.asarray(
        [
            value
            for name, value in balanced_accuracy_by_condition.items()
            if name != clean_condition
        ],
        dtype=float,
    )
    worst = float(np.min(perturbed))
    mean = float(np.mean(perturbed))
    return {
        "clean_balanced_accuracy": clean,
        "mean_perturbed_balanced_accuracy": mean,
        "worst_perturbed_balanced_accuracy": worst,
        "clean_to_mean_drop": clean - mean,
        "clean_to_worst_drop": clean - worst,
    }
