"""Shared fitting pipeline for homogeneity-pursuit IBSD classifiers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted

from ._classifier_utils import encode_binary_target, grouped_column_sums
from .logistic import fit_ridge_logistic
from .representation import IBSDTransformer, _as_image_batch


IntArray = NDArray[np.int64]


class HomogeneityIBSDClassifier(ClassifierMixin, BaseEstimator, ABC):
    """Common ridge-logistic IBSD pipeline with pluggable group detection."""

    def __init__(
        self,
        *,
        initial_basis_count: int = 4,
        growth_factor: int = 2,
        residual_tolerance: float = 1e-5,
        max_levels: int = 7,
        degree: int = 1,
        rcond: float = 1e-12,
        basis_strategy: str = "hierarchical",
        detail_coordinate_system: str = "pivoted",
        compute_operator_diagnostics: bool = False,
        zero_variance_tolerance: float = 1e-12,
        initial_ridge_penalty: float = 0.01,
        final_ridge_penalty: float = 0.01,
        newton_tolerance: float = 1e-8,
        newton_max_iter: int = 100,
    ) -> None:
        self.initial_basis_count = initial_basis_count
        self.growth_factor = growth_factor
        self.residual_tolerance = residual_tolerance
        self.max_levels = max_levels
        self.degree = degree
        self.rcond = rcond
        self.basis_strategy = basis_strategy
        self.detail_coordinate_system = detail_coordinate_system
        self.compute_operator_diagnostics = compute_operator_diagnostics
        self.zero_variance_tolerance = zero_variance_tolerance
        self.initial_ridge_penalty = initial_ridge_penalty
        self.final_ridge_penalty = final_ridge_penalty
        self.newton_tolerance = newton_tolerance
        self.newton_max_iter = newton_max_iter

    def _validate_common_parameters(self) -> None:
        for name in (
            "zero_variance_tolerance",
            "initial_ridge_penalty",
            "final_ridge_penalty",
            "newton_tolerance",
        ):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if isinstance(self.newton_max_iter, bool) or not isinstance(
            self.newton_max_iter, (int, np.integer)
        ):
            raise TypeError("newton_max_iter must be an integer")
        if self.newton_max_iter < 1:
            raise ValueError("newton_max_iter must be positive")

    @abstractmethod
    def _validate_detector_parameters(self) -> None:
        """Validate parameters used only by the homogeneity detector."""

    @abstractmethod
    def _detect_groups(
        self,
        *,
        preliminary_coef: NDArray[np.float64],
        retained_indices: IntArray,
        retained_positions: IntArray,
        level_slices: tuple[slice, ...],
    ) -> tuple[
        tuple[IntArray, ...],
        tuple[tuple[IntArray, ...], ...],
        bool,
        dict[str, Any],
    ]:
        """Return global groups, groups by level, convergence, and diagnostics."""

    def fit(self, X: ArrayLike, y: ArrayLike) -> "HomogeneityIBSDClassifier":
        """Fit the common representation, ridge, grouping, and ridge-refit stages."""

        self._validate_common_parameters()
        self._validate_detector_parameters()
        images = _as_image_batch(X)
        self.classes_, target = encode_binary_target(y, images.shape[0])
        self.transformer_ = IBSDTransformer(
            initial_basis_count=self.initial_basis_count,
            growth_factor=self.growth_factor,
            residual_tolerance=self.residual_tolerance,
            max_levels=self.max_levels,
            degree=self.degree,
            rcond=self.rcond,
            basis_strategy=self.basis_strategy,
            detail_coordinate_system=self.detail_coordinate_system,
            compute_operator_diagnostics=self.compute_operator_diagnostics,
        )
        features = self.transformer_.fit_transform(images)

        means = np.mean(features, axis=0)
        scales = np.std(features, axis=0)
        retained = scales > self.zero_variance_tolerance
        safe_scales = scales.copy()
        safe_scales[~retained] = 1.0
        standardized = (features[:, retained] - means[retained]) / safe_scales[retained]
        initial_fit = fit_ridge_logistic(
            standardized,
            target,
            ridge_penalty=self.initial_ridge_penalty,
            tolerance=self.newton_tolerance,
            max_iter=self.newton_max_iter,
        )

        retained_indices = np.flatnonzero(retained).astype(np.int64)
        retained_positions = np.full(features.shape[1], -1, dtype=np.int64)
        retained_positions[retained_indices] = np.arange(retained_indices.size)
        (
            self.groups_,
            self.groups_by_level_,
            detector_converged,
            detector_diagnostics,
        ) = self._detect_groups(
            preliminary_coef=initial_fit.coef,
            retained_indices=retained_indices,
            retained_positions=retained_positions,
            level_slices=self.transformer_.level_slices_,
        )

        standardized_full = np.zeros_like(features)
        standardized_full[:, retained] = standardized
        grouped = grouped_column_sums(standardized_full, self.groups_)
        group_means = np.mean(grouped, axis=0) if grouped.shape[1] else np.empty(0)
        group_scales = np.std(grouped, axis=0) if grouped.shape[1] else np.empty(0)
        active_groups = group_scales > self.zero_variance_tolerance
        final_design = (
            (grouped[:, active_groups] - group_means[active_groups])
            / group_scales[active_groups]
        )
        final_fit = fit_ridge_logistic(
            final_design,
            target,
            ridge_penalty=self.final_ridge_penalty,
            tolerance=self.newton_tolerance,
            max_iter=self.newton_max_iter,
        )

        expanded = np.zeros(features.shape[1], dtype=np.float64)
        effective_intercept = final_fit.intercept
        active_positions = np.flatnonzero(active_groups)
        for coefficient, group_position in zip(
            final_fit.coef, active_positions, strict=True
        ):
            group = self.groups_[group_position]
            multiplier = coefficient / group_scales[group_position]
            expanded[group] = multiplier / safe_scales[group]
            effective_intercept -= multiplier * group_means[group_position]
            effective_intercept -= float(np.sum(expanded[group] * means[group]))

        self.feature_means_ = means
        self.feature_scales_ = safe_scales
        self.retained_feature_mask_ = retained
        self.group_means_ = group_means
        self.group_scales_ = group_scales
        self.active_group_mask_ = active_groups
        self.initial_coef_ = initial_fit.coef.reshape(1, -1)
        self.initial_intercept_ = np.asarray([initial_fit.intercept])
        self.group_coef_ = final_fit.coef.reshape(1, -1)
        self.final_group_intercept_ = np.asarray([final_fit.intercept])
        self.coef_ = expanded.reshape(1, -1)
        self.intercept_ = np.asarray([effective_intercept])
        self.n_groups_ = len(self.groups_)
        self.n_active_groups_ = int(np.sum(active_groups))
        self.n_features_in_ = self.transformer_.n_features_in_
        self.converged_ = bool(
            initial_fit.converged and detector_converged and final_fit.converged
        )
        # Ridge regularization rules out the non-finite separation behavior of
        # the former strict implementation. These attributes are retained for
        # backward-compatible result schemas.
        self.separation_detected_ = False
        self.used_finite_iterate_fallback_ = False
        self.diagnostics_ = {
            "representation": self.transformer_.diagnostics_,
            "n_retained_features": int(np.sum(retained)),
            "n_dropped_zero_variance_features": int(np.sum(~retained)),
            "initial_ridge_converged": initial_fit.converged,
            "initial_ridge_iterations": initial_fit.n_iter,
            "n_groups": self.n_groups_,
            "n_active_groups": self.n_active_groups_,
            "final_ridge_converged": final_fit.converged,
            "final_ridge_iterations": final_fit.n_iter,
            "final_gradient_norm": final_fit.gradient_norm,
            **detector_diagnostics,
        }
        return self

    def decision_function(self, X: ArrayLike) -> NDArray[np.float64]:
        check_is_fitted(self, attributes=["transformer_", "coef_", "classes_"])
        return self.transformer_.transform(X) @ self.coef_[0] + self.intercept_[0]

    def predict_proba(self, X: ArrayLike) -> NDArray[np.float64]:
        positive = expit(self.decision_function(X))
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X: ArrayLike) -> NDArray:
        return self.classes_[(self.decision_function(X) > 0.0).astype(np.int64)]
