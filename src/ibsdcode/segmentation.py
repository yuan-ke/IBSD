"""Binary segmentation for C-IBSD coefficient grouping."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


IntArray = NDArray[np.int64]


def _segment_score(values: NDArray[np.float64], start: int, stop: int) -> float:
    block = values[start:stop]
    if block.size <= 1:
        return 0.0
    return float(np.sum((block - np.mean(block)) ** 2) / (block.size - 1))


def binary_segmentation_groups(
    coefficients: ArrayLike, *, threshold: float
) -> tuple[IntArray, ...]:
    """Group coefficient indices using the recursive manuscript rule.

    Coefficients are stably sorted. A segment is split only when its mean
    squared deviation exceeds ``threshold``; the minimizing two-segment split
    is used, with the leftmost split breaking exact ties.
    """

    values = np.asarray(coefficients, dtype=np.float64)
    if values.ndim != 1 or values.size < 1 or not np.isfinite(values).all():
        raise ValueError("coefficients must be a nonempty finite vector")
    if np.isnan(threshold) or threshold < 0:
        raise ValueError("threshold must be nonnegative")

    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    segments: list[tuple[int, int]] = []

    def recurse(start: int, stop: int) -> None:
        if stop - start <= 1 or _segment_score(sorted_values, start, stop) <= threshold:
            segments.append((start, stop))
            return
        best_split = start + 1
        best_score = np.inf
        # The manuscript uses inclusive one-based endpoints and denominator
        # j-i, which is one less than this half-open segment's length.
        denominator = stop - start - 1
        for split in range(start + 1, stop):
            left = sorted_values[start:split]
            right = sorted_values[split:stop]
            score = (
                np.sum((left - np.mean(left)) ** 2)
                + np.sum((right - np.mean(right)) ** 2)
            ) / denominator
            if score < best_score:
                best_score = float(score)
                best_split = split
        recurse(start, best_split)
        recurse(best_split, stop)

    recurse(0, values.size)
    return tuple(np.sort(order[start:stop]).astype(np.int64) for start, stop in segments)
