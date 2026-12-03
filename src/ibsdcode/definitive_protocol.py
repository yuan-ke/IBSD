"""Locked post-JASA simulation protocol components.

The functions in this module are shared by the end-to-end smoke test and the
later definitive 200-replication runner. They contain no manuscript-writing
logic and never use test observations for fitting or tuning.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import clone
from sklearn.metrics import balanced_accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from .baselines import (
    RawPixelRandomForestClassifier,
    RawPixelSVMClassifier,
    RidgeLogisticClassifier,
    UngroupedIBSDClassifier,
)
from .experiments import select_one_standard_error
from .ibsd import CIBSDClassifier
from .neural import TorchImageClassifier
from .rhibsd import FIBSDClassifier


MASTER_SEED = 2026
SAMPLE_SIZES = (10, 20, 40, 80)
MODELS12_METHODS = (
    "C-IBSD",
    "F-IBSD",
    "Naive IBSD",
    "Ridge Logistic",
    "SVM",
    "RF",
    "DNN",
    "CNN",
)


def replication_seeds(n_replications: int, *, master_seed: int = MASTER_SEED) -> tuple[int, ...]:
    """Draw distinct replication seeds from one sequential master stream."""

    if n_replications < 1:
        raise ValueError("n_replications must be positive")
    generator = np.random.default_rng(master_seed)
    values = generator.choice(
        np.iinfo(np.int32).max, size=n_replications, replace=False
    )
    return tuple(int(value) for value in values)


def _models12_candidates(method: str, seed: int) -> list[tuple[str, Any]]:
    common = dict(
        max_levels=4,
        residual_tolerance=1e-14,
        basis_strategy="hierarchical",
    )
    if method == "C-IBSD":
        settings = (
            (0.2, 0.05, 0.2),
            (0.2, 0.01, 0.2),
            (0.05, 0.01, 0.2),
            (0.2, 0.002, 0.05),
            (0.05, 0.002, 0.2),
            (0.01, 0.0005, 0.01),
            (0.005, 0.0001, 0.005),
        )
        return [
            (
                f"initial={initial:g},change={change:g},final={final:g}",
                CIBSDClassifier(
                    **common,
                    initial_ridge_penalty=initial,
                    segmentation_delta=change,
                    final_ridge_penalty=final,
                ),
            )
            for initial, change, final in settings
        ]
    if method == "F-IBSD":
        settings = (
            (0.2, 2.0, 0.2),
            (0.2, 0.5, 0.2),
            (0.05, 0.5, 0.2),
            (0.2, 0.1, 0.05),
            (0.05, 0.1, 0.2),
            (0.01, 0.02, 0.01),
            (0.005, 0.005, 0.005),
        )
        return [
            (
                f"initial={initial:g},fusion={fusion:g},final={final:g}",
                FIBSDClassifier(
                    **common,
                    initial_ridge_penalty=initial,
                    fusion_penalty=fusion,
                    final_ridge_penalty=final,
                ),
            )
            for initial, fusion, final in settings
        ]
    if method == "Naive IBSD":
        return [
            (
                f"ridge={penalty:g}",
                UngroupedIBSDClassifier(
                    max_levels=4,
                    residual_tolerance=1e-14,
                    basis_strategy="complete",
                    screen_zero_variance=True,
                    standardize=True,
                    ridge_penalty=penalty,
                ),
            )
            for penalty in (2.0, 0.2, 0.05, 0.02, 0.01, 0.005, 0.002, 0.0002)
        ]
    if method == "Ridge Logistic":
        return [
            (f"ridge={penalty:g}", RidgeLogisticClassifier(ridge_penalty=penalty))
            for penalty in (2.0, 0.2, 0.05, 0.01, 0.005)
        ]
    if method == "RF":
        return [
            (
                f"depth={depth if depth is not None else 'none'},leaf={leaf}",
                RawPixelRandomForestClassifier(
                    n_estimators=200,
                    max_depth=depth,
                    min_samples_leaf=leaf,
                    random_state=seed,
                    n_jobs=1,
                ),
            )
            for depth, leaf in ((4, 4), (8, 2), (None, 1))
        ]
    raise ValueError(f"no log-loss candidate grid for method {method!r}")


def _select_svm(X: np.ndarray, y: np.ndarray, seed: int) -> tuple[Any, dict[str, Any]]:
    n_pixels = int(np.prod(X.shape[1:]))
    candidates = [
        (
            f"C={c_value:g},gamma={multiplier:g}/p",
            RawPixelSVMClassifier(
                C=c_value,
                gamma=multiplier / n_pixels,
                calibrate_probabilities=False,
                random_state=seed,
            ),
        )
        for c_value in (0.1, 1.0, 10.0)
        for multiplier in (0.25, 1.0, 4.0)
    ]
    splitter = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    scores = [[] for _ in candidates]
    for train_index, validation_index in splitter.split(X, y):
        for index, (_, estimator) in enumerate(candidates):
            fitted = clone(estimator).fit(X[train_index], y[train_index])
            scores[index].append(
                balanced_accuracy_score(
                    y[validation_index], fitted.predict(X[validation_index])
                )
            )
    means = np.asarray([np.mean(values) for values in scores])
    best_index = int(np.argmax(means))
    best_se = float(np.std(scores[best_index], ddof=1) / np.sqrt(3))
    eligible = np.flatnonzero(means >= means[best_index] - best_se)
    selected_index = int(eligible[0])
    label, estimator = candidates[selected_index]
    return clone(estimator), {
        "selected": label,
        "rule": "one_standard_error_balanced_accuracy",
        "best_mean_balanced_accuracy": float(means[best_index]),
        "best_standard_error": best_se,
    }


def _fixed_neural(method: str, seed: int) -> Any:
    common = dict(
        learning_rate=1e-3,
        weight_decay=1e-3,
        dropout=0.10,
        max_epochs=60,
        patience=8,
        validation_fraction=0.2,
        random_state=seed,
        n_threads=1,
    )
    if method == "DNN":
        return TorchImageClassifier(
            architecture="dnn", hidden_units=(64, 32), **common
        )
    if method == "CNN":
        return TorchImageClassifier(
            architecture="cnn",
            cnn_channels=(8, 16),
            cnn_dense_units=32,
            **common,
        )
    raise ValueError(method)


def fit_models12_method(
    method: str, X: np.ndarray, y: np.ndarray, *, seed: int
) -> tuple[Any, dict[str, Any]]:
    """Fit one locked Models 1--2 method using training data only."""

    if method == "SVM":
        estimator, tuning = _select_svm(X, y, seed)
    elif method in {"DNN", "CNN"}:
        estimator = _fixed_neural(method, seed)
        tuning = {"selected": "fixed_training_internal_early_stopping", "rule": "fixed"}
    else:
        estimator, tuning = select_one_standard_error(
            _models12_candidates(method, seed),
            X,
            y,
            n_splits=3,
            random_state=seed,
        )
    estimator.fit(X, y)
    return estimator, tuning


def evaluate_models12_method(
    method: str, estimator: Any, X: np.ndarray, y: np.ndarray
) -> dict[str, Any]:
    """Return metrics with SVM probability scores explicitly excluded."""

    predicted = np.asarray(estimator.predict(X))
    score = (
        np.asarray(estimator.decision_function(X), dtype=float)
        if hasattr(estimator, "decision_function")
        else np.asarray(estimator.predict_proba(X)[:, 1], dtype=float)
    )
    output: dict[str, Any] = {
        "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
        "roc_auc": float(roc_auc_score(y, score)),
        "converged": bool(getattr(estimator, "converged_", True)),
        "n_groups": getattr(estimator, "n_groups_", ""),
        "selected_epoch": getattr(estimator, "best_epoch_", ""),
    }
    if method == "SVM":
        output.update({"log_loss": "", "brier_score": "", "probabilities_calibrated": False})
    else:
        probability = np.asarray(estimator.predict_proba(X)[:, 1], dtype=float)
        output.update(
            {
                "log_loss": float(log_loss(y, probability, labels=[0, 1])),
                "brier_score": float(np.mean((probability - y) ** 2)),
                "probabilities_calibrated": True,
            }
        )
    return output
