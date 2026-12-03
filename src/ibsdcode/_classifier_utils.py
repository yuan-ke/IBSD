"""Shared private helpers for the two IBSD classifiers."""

from __future__ import annotations

import warnings

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression


FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


def encode_binary_target(y: ArrayLike, n_samples: int) -> tuple[NDArray, FloatArray]:
    target = np.asarray(y)
    if target.ndim != 1 or target.shape[0] != n_samples:
        raise ValueError("y must be one-dimensional with one label per image")
    classes, encoded = np.unique(target, return_inverse=True)
    if classes.size != 2:
        raise ValueError(f"IBSD classifiers require exactly two classes; got {classes.size}")
    return classes, encoded.astype(np.float64)


def fit_l1_logistic_no_intercept(
    X: FloatArray,
    y: FloatArray,
    *,
    penalty: float,
    tolerance: float,
    max_iter: int,
    random_state: int | None,
) -> tuple[FloatArray, bool, int]:
    """Fit the strict method's preliminary lasso under a mean-loss convention."""

    if not np.isfinite(penalty) or penalty <= 0:
        raise ValueError("initial_l1_penalty must be finite and positive")
    c_value = 1.0 / (X.shape[0] * penalty)
    model = LogisticRegression(
        C=c_value,
        l1_ratio=1.0,
        solver="liblinear",
        fit_intercept=False,
        tol=tolerance,
        max_iter=max_iter,
        random_state=random_state,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(X, y.astype(np.int64))
    warned = any(issubclass(item.category, ConvergenceWarning) for item in caught)
    return np.asarray(model.coef_[0], dtype=np.float64), not warned, int(model.n_iter_[0])


def grouped_column_sums(X: FloatArray, groups: tuple[IntArray, ...]) -> FloatArray:
    if not groups:
        return np.empty((X.shape[0], 0), dtype=np.float64)
    return np.column_stack([np.sum(X[:, group], axis=1) for group in groups])
