"""Small-sample utilities used by the Fashion-MNIST experiment."""

from __future__ import annotations

import numpy as np


def balanced_subsample(
    X: np.ndarray, y: np.ndarray, n_per_class: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Draw a reproducible balanced binary training sample."""

    generator = np.random.default_rng(seed)
    selected: list[int] = []
    for label in (0, 1):
        candidates = np.flatnonzero(y == label)
        if candidates.size < n_per_class:
            raise ValueError(f"class {label} has fewer than {n_per_class} observations")
        selected.extend(
            generator.choice(candidates, size=n_per_class, replace=False).tolist()
        )
    indices = np.asarray(selected)[generator.permutation(2 * n_per_class)]
    return X[indices].copy(), y[indices].copy()
