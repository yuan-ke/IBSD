"""One-dimensional fused denoising and coefficient grouping for F-IBSD."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import solve_banded


FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class FusionFit:
    """Fused-denoising solution and ADMM diagnostics."""

    values: FloatArray
    converged: bool
    n_iter: int
    primal_residual: float
    dual_residual: float


def fused_denoise(
    values: ArrayLike,
    *,
    penalty: float,
    rho: float = 1.0,
    tolerance: float = 1e-7,
    max_iter: int = 2000,
) -> FusionFit:
    """Solve ``0.5 ||theta-y||^2 + penalty ||D theta||_1`` by ADMM."""

    y = np.asarray(values, dtype=np.float64)
    if y.ndim != 1 or y.size < 1 or not np.isfinite(y).all():
        raise ValueError("values must be a nonempty finite vector")
    for name, value, allow_zero in (
        ("penalty", penalty, True),
        ("rho", rho, False),
        ("tolerance", tolerance, False),
    ):
        if not np.isfinite(value) or value < 0 or (not allow_zero and value == 0):
            qualifier = "nonnegative" if allow_zero else "positive"
            raise ValueError(f"{name} must be finite and {qualifier}")
    if isinstance(max_iter, bool) or not isinstance(max_iter, (int, np.integer)):
        raise TypeError("max_iter must be an integer")
    if max_iter < 1:
        raise ValueError("max_iter must be positive")
    if y.size == 1 or penalty == 0:
        return FusionFit(y.copy(), True, 0, 0.0, 0.0)

    n = y.size
    theta = y.copy()
    z = np.diff(theta)
    dual = np.zeros(n - 1, dtype=np.float64)
    diagonal = np.full(n, 1.0 + 2.0 * rho)
    diagonal[[0, -1]] = 1.0 + rho
    banded = np.zeros((3, n), dtype=np.float64)
    banded[0, 1:] = -rho
    banded[1] = diagonal
    banded[2, :-1] = -rho
    converged = False
    primal = dual_residual = np.inf

    for iteration in range(1, max_iter + 1):
        difference_term = z - dual
        dt = np.empty(n, dtype=np.float64)
        dt[0] = -difference_term[0]
        dt[-1] = difference_term[-1]
        if n > 2:
            dt[1:-1] = difference_term[:-1] - difference_term[1:]
        theta = solve_banded((1, 1), banded, y + rho * dt)
        differences = np.diff(theta)
        old_z = z.copy()
        shifted = differences + dual
        z = np.sign(shifted) * np.maximum(np.abs(shifted) - penalty / rho, 0.0)
        dual += differences - z
        primal = float(np.linalg.norm(differences - z))
        dual_residual = float(rho * np.linalg.norm(z - old_z))
        scale = max(
            1.0,
            float(np.linalg.norm(differences)),
            float(np.linalg.norm(z)),
            float(np.linalg.norm(rho * dual)),
        )
        if max(primal, dual_residual) <= tolerance * scale:
            converged = True
            break

    return FusionFit(
        values=np.asarray(theta, dtype=np.float64),
        converged=converged,
        n_iter=iteration,
        primal_residual=primal,
        dual_residual=dual_residual,
    )


def fused_groups(
    coefficients: ArrayLike,
    *,
    penalty: float,
    rho: float = 1.0,
    tolerance: float = 1e-7,
    max_iter: int = 2000,
    group_tolerance: float = 1e-5,
) -> tuple[tuple[IntArray, ...], FusionFit]:
    """Sort coefficients, fuse adjacent values, and map groups to input indices."""

    values = np.asarray(coefficients, dtype=np.float64)
    if values.ndim != 1 or values.size < 1 or not np.isfinite(values).all():
        raise ValueError("coefficients must be a nonempty finite vector")
    if not np.isfinite(group_tolerance) or group_tolerance < 0:
        raise ValueError("group_tolerance must be finite and nonnegative")
    order = np.argsort(values, kind="mergesort")
    fit = fused_denoise(
        values[order], penalty=penalty, rho=rho, tolerance=tolerance, max_iter=max_iter
    )
    boundaries = np.flatnonzero(np.abs(np.diff(fit.values)) > group_tolerance) + 1
    sorted_groups = np.split(order, boundaries)
    groups = tuple(np.sort(group).astype(np.int64) for group in sorted_groups)
    return groups, fit
