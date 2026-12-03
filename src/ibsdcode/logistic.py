"""Stable numerical routines for binary logistic regression."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import expit


FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class LogisticFit:
    """Result and numerical diagnostics from a logistic solver."""

    coef: FloatArray
    intercept: float
    converged: bool
    n_iter: int
    objective: float
    gradient_norm: float
    separation_detected: bool = False
    used_finite_iterate_fallback: bool = False


def _validate_xy(X: ArrayLike, y: ArrayLike) -> tuple[FloatArray, FloatArray]:
    design = np.asarray(X, dtype=np.float64)
    target = np.asarray(y, dtype=np.float64)
    if design.ndim != 2:
        raise ValueError("X must be a two-dimensional design matrix")
    if target.ndim != 1 or target.shape[0] != design.shape[0]:
        raise ValueError("y must be one-dimensional with one value per row of X")
    if design.shape[0] < 1 or not np.isfinite(design).all():
        raise ValueError("X must be nonempty and finite")
    if not np.isfinite(target).all() or not np.all((target == 0) | (target == 1)):
        raise ValueError("y must contain only binary values 0 and 1")
    return design, target


def logistic_loss_gradient_hessian(
    X: ArrayLike,
    y: ArrayLike,
    coef: ArrayLike,
    *,
    intercept: float = 0.0,
    ridge_penalty: float = 0.0,
    fit_intercept: bool = True,
) -> tuple[float, FloatArray, FloatArray]:
    """Return mean penalized loss, gradient, and Hessian.

    The intercept is never penalized. When ``fit_intercept`` is true, it is
    the first coordinate of the returned gradient and Hessian.
    """

    design, target = _validate_xy(X, y)
    beta = np.asarray(coef, dtype=np.float64)
    if beta.shape != (design.shape[1],) or not np.isfinite(beta).all():
        raise ValueError("coef must be a finite vector matching X columns")
    if not np.isfinite(intercept):
        raise ValueError("intercept must be finite")
    if not np.isfinite(ridge_penalty) or ridge_penalty < 0:
        raise ValueError("ridge_penalty must be finite and nonnegative")

    eta = design @ beta + (float(intercept) if fit_intercept else 0.0)
    probability = expit(eta)
    residual = probability - target
    weights = probability * (1.0 - probability)
    n_samples = design.shape[0]
    loss = float(np.mean(np.logaddexp(0.0, eta) - target * eta))
    loss += 0.5 * float(ridge_penalty) * float(beta @ beta)

    coef_gradient = design.T @ residual / n_samples + ridge_penalty * beta
    coef_hessian = (design.T * weights) @ design / n_samples
    coef_hessian.flat[:: design.shape[1] + 1] += ridge_penalty
    if not fit_intercept:
        return loss, coef_gradient, coef_hessian

    gradient = np.concatenate(([float(np.mean(residual))], coef_gradient))
    hessian = np.empty((design.shape[1] + 1, design.shape[1] + 1))
    hessian[0, 0] = float(np.mean(weights))
    cross = design.T @ weights / n_samples
    hessian[0, 1:] = cross
    hessian[1:, 0] = cross
    hessian[1:, 1:] = coef_hessian
    return loss, gradient, hessian


def _newton_step(hessian: FloatArray, gradient: FloatArray) -> FloatArray:
    try:
        return np.linalg.solve(hessian, gradient)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(hessian, gradient, rcond=None)[0]


def fit_ridge_logistic(
    X: ArrayLike,
    y: ArrayLike,
    *,
    ridge_penalty: float,
    tolerance: float = 1e-8,
    max_iter: int = 100,
    initial_coef: ArrayLike | None = None,
    initial_intercept: float = 0.0,
) -> LogisticFit:
    """Fit ridge logistic regression with an unpenalized intercept."""

    design, target = _validate_xy(X, y)
    if not np.isfinite(ridge_penalty) or ridge_penalty <= 0:
        raise ValueError("ridge_penalty must be finite and positive")
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be finite and positive")
    if isinstance(max_iter, bool) or not isinstance(max_iter, (int, np.integer)):
        raise TypeError("max_iter must be an integer")
    if max_iter < 1:
        raise ValueError("max_iter must be positive")

    beta = (
        np.zeros(design.shape[1], dtype=np.float64)
        if initial_coef is None
        else np.asarray(initial_coef, dtype=np.float64).copy()
    )
    if beta.shape != (design.shape[1],) or not np.isfinite(beta).all():
        raise ValueError("initial_coef must be finite and match X columns")
    intercept = float(initial_intercept)
    converged = False
    n_iter = 0

    for iteration in range(1, max_iter + 1):
        objective, gradient, hessian = logistic_loss_gradient_hessian(
            design,
            target,
            beta,
            intercept=intercept,
            ridge_penalty=ridge_penalty,
            fit_intercept=True,
        )
        gradient_norm = float(np.linalg.norm(gradient, ord=np.inf))
        if gradient_norm <= tolerance:
            converged = True
            n_iter = iteration - 1
            break
        step = _newton_step(hessian, gradient)
        parameters = np.concatenate(([intercept], beta))
        step_scale = 1.0
        accepted = False
        while step_scale >= 2.0**-30:
            candidate = parameters - step_scale * step
            candidate_objective, _, _ = logistic_loss_gradient_hessian(
                design,
                target,
                candidate[1:],
                intercept=float(candidate[0]),
                ridge_penalty=ridge_penalty,
                fit_intercept=True,
            )
            if np.isfinite(candidate_objective) and candidate_objective <= objective:
                intercept = float(candidate[0])
                beta = candidate[1:]
                accepted = True
                break
            step_scale *= 0.5
        n_iter = iteration
        if not accepted:
            break
        if float(np.linalg.norm(step_scale * step, ord=np.inf)) <= tolerance:
            converged = True
            break

    objective, gradient, _ = logistic_loss_gradient_hessian(
        design,
        target,
        beta,
        intercept=intercept,
        ridge_penalty=ridge_penalty,
        fit_intercept=True,
    )
    final_gradient_norm = float(np.linalg.norm(gradient, ord=np.inf))
    converged = bool(converged and final_gradient_norm <= 10.0 * tolerance)
    return LogisticFit(
        coef=beta,
        intercept=intercept,
        converged=converged,
        n_iter=n_iter,
        objective=objective,
        gradient_norm=final_gradient_norm,
    )


def fit_unpenalized_logistic_no_intercept(
    X: ArrayLike,
    y: ArrayLike,
    *,
    tolerance: float = 1e-8,
    max_iter: int = 100,
    initial_coef: ArrayLike | None = None,
    separation_margin: float = 12.0,
) -> LogisticFit:
    """Fit strict no-intercept logistic IRLS, retaining its last finite iterate."""

    design, target = _validate_xy(X, y)
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be finite and positive")
    if isinstance(max_iter, bool) or not isinstance(max_iter, (int, np.integer)):
        raise TypeError("max_iter must be an integer")
    if max_iter < 1:
        raise ValueError("max_iter must be positive")
    if not np.isfinite(separation_margin) or separation_margin <= 0:
        raise ValueError("separation_margin must be finite and positive")

    beta = (
        np.zeros(design.shape[1], dtype=np.float64)
        if initial_coef is None
        else np.asarray(initial_coef, dtype=np.float64).copy()
    )
    if beta.shape != (design.shape[1],) or not np.isfinite(beta).all():
        raise ValueError("initial_coef must be finite and match X columns")

    converged = False
    finite_fallback = False
    n_iter = 0
    for iteration in range(1, max_iter + 1):
        objective, gradient, hessian = logistic_loss_gradient_hessian(
            design, target, beta, fit_intercept=False
        )
        gradient_norm = float(np.linalg.norm(gradient, ord=np.inf))
        if gradient_norm <= tolerance:
            converged = True
            n_iter = iteration - 1
            break
        step = _newton_step(hessian, gradient)
        step_scale = 1.0
        accepted = False
        while step_scale >= 2.0**-30:
            candidate = beta - step_scale * step
            if np.isfinite(candidate).all():
                candidate_objective, _, _ = logistic_loss_gradient_hessian(
                    design, target, candidate, fit_intercept=False
                )
                if candidate_objective <= objective:
                    beta = candidate
                    accepted = True
                    break
            step_scale *= 0.5
        n_iter = iteration
        if not accepted:
            finite_fallback = True
            break
        if float(np.linalg.norm(step_scale * step, ord=np.inf)) <= tolerance:
            converged = True
            break
    if not converged and n_iter >= max_iter:
        finite_fallback = True

    objective, gradient, _ = logistic_loss_gradient_hessian(
        design, target, beta, fit_intercept=False
    )
    final_gradient_norm = float(np.linalg.norm(gradient, ord=np.inf))
    converged = bool(converged and final_gradient_norm <= 10.0 * tolerance)
    if not converged:
        finite_fallback = True
    signed_margin = (2.0 * target - 1.0) * (design @ beta)
    perfect = bool(np.all(signed_margin > 0.0))
    # A coefficient vector with every signed margin strictly positive is itself
    # a separating direction, so the unpenalized likelihood has no finite
    # maximizer even if floating-point saturation makes the gradient look small.
    quasi_separation = bool(
        np.all(signed_margin >= -tolerance)
        and np.max(signed_margin) >= separation_margin
    )
    separation = perfect or quasi_separation
    if separation:
        finite_fallback = True
        converged = False
    return LogisticFit(
        coef=beta,
        intercept=0.0,
        converged=converged,
        n_iter=n_iter,
        objective=objective,
        gradient_norm=final_gradient_norm,
        separation_detected=separation,
        used_finite_iterate_fallback=finite_fallback,
    )
