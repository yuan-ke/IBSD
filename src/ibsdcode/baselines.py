"""Classical and representation-ablation comparators for image experiments."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.validation import check_is_fitted

from ._classifier_utils import encode_binary_target
from .logistic import fit_ridge_logistic
from .representation import IBSDTransformer, _as_image_batch


class RawPixelRidgeClassifier(ClassifierMixin, BaseEstimator):
    """Ridge logistic regression on training-standardized raw pixels."""

    def __init__(self, *, C: float = 1.0, max_iter: int = 2000, random_state: int | None = None):
        self.C = C
        self.max_iter = max_iter
        self.random_state = random_state

    def fit(self, X: ArrayLike, y: ArrayLike) -> "RawPixelRidgeClassifier":
        images = _as_image_batch(X)
        self.image_shape_ = images.shape[1:]
        self.classes_, target = encode_binary_target(y, images.shape[0])
        flattened = images.reshape(images.shape[0], -1)
        self.scaler_ = StandardScaler().fit(flattened)
        self.model_ = LogisticRegression(
            C=self.C,
            l1_ratio=0.0,
            solver="lbfgs",
            max_iter=self.max_iter,
            random_state=self.random_state,
        ).fit(self.scaler_.transform(flattened), target.astype(int))
        self.n_features_in_ = flattened.shape[1]
        self.converged_ = bool(self.model_.n_iter_[0] < self.max_iter)
        return self

    def _features(self, X: ArrayLike) -> np.ndarray:
        check_is_fitted(self, ["model_", "scaler_", "image_shape_"])
        images = _as_image_batch(X)
        if images.shape[1:] != self.image_shape_:
            raise ValueError("prediction image shape differs from training shape")
        return self.scaler_.transform(images.reshape(images.shape[0], -1))

    def predict_proba(self, X: ArrayLike) -> np.ndarray:
        return self.model_.predict_proba(self._features(X))

    def decision_function(self, X: ArrayLike) -> np.ndarray:
        return self.model_.decision_function(self._features(X))

    def predict(self, X: ArrayLike) -> np.ndarray:
        return self.classes_[self.model_.predict(self._features(X))]


class RidgeLogisticClassifier(ClassifierMixin, BaseEstimator):
    """Mean-loss ridge-logistic regression on standardized raw pixels."""

    def __init__(
        self,
        *,
        ridge_penalty: float = 0.01,
        zero_variance_tolerance: float = 1e-12,
        newton_tolerance: float = 1e-8,
        newton_max_iter: int = 100,
    ) -> None:
        self.ridge_penalty = ridge_penalty
        self.zero_variance_tolerance = zero_variance_tolerance
        self.newton_tolerance = newton_tolerance
        self.newton_max_iter = newton_max_iter

    def fit(self, X: ArrayLike, y: ArrayLike) -> "RidgeLogisticClassifier":
        if not np.isfinite(self.ridge_penalty) or self.ridge_penalty <= 0:
            raise ValueError("ridge_penalty must be finite and positive")
        images = _as_image_batch(X)
        self.image_shape_ = images.shape[1:]
        self.classes_, target = encode_binary_target(y, images.shape[0])
        flattened = images.reshape(images.shape[0], -1)
        means = np.mean(flattened, axis=0)
        scales = np.std(flattened, axis=0)
        retained = scales > self.zero_variance_tolerance
        if not np.any(retained):
            raise ValueError("all pixels have zero training-sample variance")
        safe_scales = scales.copy()
        safe_scales[~retained] = 1.0
        standardized = (
            flattened[:, retained] - means[retained]
        ) / safe_scales[retained]
        fitted = fit_ridge_logistic(
            standardized,
            target,
            ridge_penalty=self.ridge_penalty,
            tolerance=self.newton_tolerance,
            max_iter=self.newton_max_iter,
        )
        standardized_full = np.zeros(flattened.shape[1], dtype=np.float64)
        standardized_full[retained] = fitted.coef
        effective_coef = standardized_full / safe_scales
        effective_intercept = fitted.intercept - float(effective_coef @ means)

        self.pixel_means_ = means
        self.pixel_scales_ = safe_scales
        self.retained_pixel_mask_ = retained
        self.standardized_coef_ = standardized_full.reshape(1, -1)
        self.standardized_intercept_ = np.asarray([fitted.intercept])
        self.coef_ = effective_coef.reshape(1, -1)
        self.intercept_ = np.asarray([effective_intercept])
        self.n_features_in_ = flattened.shape[1]
        self.n_retained_features_ = int(np.sum(retained))
        self.converged_ = bool(fitted.converged)
        self.diagnostics_ = {
            "n_retained_pixels": self.n_retained_features_,
            "n_dropped_zero_variance_pixels": int(np.sum(~retained)),
            "ridge_converged": fitted.converged,
            "ridge_iterations": fitted.n_iter,
            "ridge_gradient_norm": fitted.gradient_norm,
        }
        return self

    def _flatten(self, X: ArrayLike) -> np.ndarray:
        check_is_fitted(self, ["coef_", "intercept_", "image_shape_"])
        images = _as_image_batch(X)
        if images.shape[1:] != self.image_shape_:
            raise ValueError("prediction image shape differs from training shape")
        return images.reshape(images.shape[0], -1)

    def decision_function(self, X: ArrayLike) -> np.ndarray:
        return self._flatten(X) @ self.coef_[0] + self.intercept_[0]

    def predict_proba(self, X: ArrayLike) -> np.ndarray:
        positive = expit(self.decision_function(X))
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X: ArrayLike) -> np.ndarray:
        encoded = (self.decision_function(X) >= 0.0).astype(np.int64)
        return self.classes_[encoded]


class RawPixelLogisticClassifier(ClassifierMixin, BaseEstimator):
    """Unpenalized logistic regression on training-standardized raw pixels."""

    def __init__(
        self,
        *,
        max_iter: int = 5000,
        tolerance: float = 1e-8,
        random_state: int | None = None,
    ) -> None:
        self.max_iter = max_iter
        self.tolerance = tolerance
        self.random_state = random_state

    def fit(self, X: ArrayLike, y: ArrayLike) -> "RawPixelLogisticClassifier":
        images = _as_image_batch(X)
        self.image_shape_ = images.shape[1:]
        self.classes_, target = encode_binary_target(y, images.shape[0])
        flattened = images.reshape(images.shape[0], -1)
        self.scaler_ = StandardScaler().fit(flattened)
        standardized = self.scaler_.transform(flattened)
        self.model_ = LogisticRegression(
            C=np.inf,
            l1_ratio=0.0,
            solver="lbfgs",
            max_iter=self.max_iter,
            tol=self.tolerance,
            random_state=self.random_state,
        ).fit(standardized, target.astype(int))
        self.n_features_in_ = flattened.shape[1]
        self.converged_ = bool(self.model_.n_iter_[0] < self.max_iter)
        signed_margin = (2.0 * target - 1.0) * self.model_.decision_function(
            standardized
        )
        self.separation_detected_ = bool(np.all(signed_margin > 0.0))
        return self

    def _features(self, X: ArrayLike) -> np.ndarray:
        check_is_fitted(self, ["model_", "scaler_", "image_shape_"])
        images = _as_image_batch(X)
        if images.shape[1:] != self.image_shape_:
            raise ValueError("prediction image shape differs from training shape")
        return self.scaler_.transform(images.reshape(images.shape[0], -1))

    def predict_proba(self, X: ArrayLike) -> np.ndarray:
        return self.model_.predict_proba(self._features(X))

    def decision_function(self, X: ArrayLike) -> np.ndarray:
        return self.model_.decision_function(self._features(X))

    def predict(self, X: ArrayLike) -> np.ndarray:
        return self.classes_[self.model_.predict(self._features(X))]


class RawPixelRandomForestClassifier(ClassifierMixin, BaseEstimator):
    """Random forest on vectorized raw pixels."""

    def __init__(
        self,
        *,
        n_estimators: int = 200,
        max_depth: int | None = None,
        min_samples_leaf: int = 1,
        max_features: str | float | int | None = "sqrt",
        random_state: int | None = None,
        n_jobs: int | None = 1,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X: ArrayLike, y: ArrayLike) -> "RawPixelRandomForestClassifier":
        images = _as_image_batch(X)
        self.image_shape_ = images.shape[1:]
        self.classes_, target = encode_binary_target(y, images.shape[0])
        flattened = images.reshape(images.shape[0], -1)
        self.model_ = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        ).fit(flattened, target.astype(int))
        self.n_features_in_ = flattened.shape[1]
        self.converged_ = True
        self.separation_detected_ = False
        return self

    def _features(self, X: ArrayLike) -> np.ndarray:
        check_is_fitted(self, ["model_", "image_shape_"])
        images = _as_image_batch(X)
        if images.shape[1:] != self.image_shape_:
            raise ValueError("prediction image shape differs from training shape")
        return images.reshape(images.shape[0], -1)

    def predict_proba(self, X: ArrayLike) -> np.ndarray:
        return self.model_.predict_proba(self._features(X))

    def predict(self, X: ArrayLike) -> np.ndarray:
        return self.classes_[self.model_.predict(self._features(X))]


class RawPixelSVMClassifier(ClassifierMixin, BaseEstimator):
    """Training-standardized RBF SVM using its direct decision rule.

    Cross-validated sigmoid calibration is optional. Without calibration,
    ``predict_proba`` returns a monotone logistic transform of the SVM margin;
    these values support common software interfaces but are not calibrated
    probabilities.
    """

    def __init__(
        self,
        *,
        C: float = 1.0,
        gamma: str | float = "scale",
        calibration_folds: int = 3,
        calibrate_probabilities: bool = False,
        random_state: int | None = None,
    ) -> None:
        self.C = C
        self.gamma = gamma
        self.calibration_folds = calibration_folds
        self.calibrate_probabilities = calibrate_probabilities
        self.random_state = random_state

    def fit(self, X: ArrayLike, y: ArrayLike) -> "RawPixelSVMClassifier":
        images = _as_image_batch(X)
        self.image_shape_ = images.shape[1:]
        self.classes_, target = encode_binary_target(y, images.shape[0])
        flattened = images.reshape(images.shape[0], -1)
        self.scaler_ = StandardScaler().fit(flattened)
        self.base_model_ = SVC(
            C=self.C,
            gamma=self.gamma,
            kernel="rbf",
            random_state=self.random_state,
        ).fit(self.scaler_.transform(flattened), target.astype(int))
        if self.calibrate_probabilities:
            self.model_ = CalibratedClassifierCV(
                SVC(
                    C=self.C,
                    gamma=self.gamma,
                    kernel="rbf",
                    random_state=self.random_state,
                ),
                method="sigmoid",
                cv=self.calibration_folds,
                ensemble=False,
            ).fit(self.scaler_.transform(flattened), target.astype(int))
        else:
            self.model_ = self.base_model_
        self.n_features_in_ = flattened.shape[1]
        self.converged_ = True
        self.probabilities_calibrated_ = bool(self.calibrate_probabilities)
        return self

    def _features(self, X: ArrayLike) -> np.ndarray:
        check_is_fitted(self, ["model_", "scaler_", "image_shape_"])
        images = _as_image_batch(X)
        if images.shape[1:] != self.image_shape_:
            raise ValueError("prediction image shape differs from training shape")
        return self.scaler_.transform(images.reshape(images.shape[0], -1))

    def predict_proba(self, X: ArrayLike) -> np.ndarray:
        features = self._features(X)
        if self.calibrate_probabilities:
            return self.model_.predict_proba(features)
        positive = expit(self.base_model_.decision_function(features))
        return np.column_stack((1.0 - positive, positive))

    def decision_function(self, X: ArrayLike) -> np.ndarray:
        return self.base_model_.decision_function(self._features(X))

    def predict(self, X: ArrayLike) -> np.ndarray:
        return self.classes_[self.base_model_.predict(self._features(X))]


class UngroupedIBSDClassifier(ClassifierMixin, BaseEstimator):
    """Ridge-logistic ablation on IBSD features without homogeneity pursuit.

    This estimator matches the representation, zero-variance screening,
    standardization, and mean-loss ridge solver used by C-IBSD and F-IBSD. It
    omits only homogeneity detection and the grouped-predictor construction.
    """

    def __init__(
        self,
        *,
        ridge_penalty: float = 0.01,
        initial_basis_count: int = 4,
        growth_factor: int = 2,
        residual_tolerance: float = 1e-5,
        max_levels: int = 4,
        degree: int = 1,
        rcond: float = 1e-12,
        basis_strategy: str = "hierarchical",
        detail_coordinate_system: str = "pivoted",
        compute_operator_diagnostics: bool = False,
        screen_zero_variance: bool = True,
        standardize: bool = True,
        zero_variance_tolerance: float = 1e-12,
        newton_tolerance: float = 1e-8,
        newton_max_iter: int = 100,
    ) -> None:
        self.ridge_penalty = ridge_penalty
        self.initial_basis_count = initial_basis_count
        self.growth_factor = growth_factor
        self.residual_tolerance = residual_tolerance
        self.max_levels = max_levels
        self.degree = degree
        self.rcond = rcond
        self.basis_strategy = basis_strategy
        self.detail_coordinate_system = detail_coordinate_system
        self.compute_operator_diagnostics = compute_operator_diagnostics
        self.screen_zero_variance = screen_zero_variance
        self.standardize = standardize
        self.zero_variance_tolerance = zero_variance_tolerance
        self.newton_tolerance = newton_tolerance
        self.newton_max_iter = newton_max_iter

    def fit(self, X: ArrayLike, y: ArrayLike) -> "UngroupedIBSDClassifier":
        if not np.isfinite(self.ridge_penalty) or self.ridge_penalty <= 0:
            raise ValueError("ridge_penalty must be finite and positive")
        if (
            not np.isfinite(self.zero_variance_tolerance)
            or self.zero_variance_tolerance < 0
        ):
            raise ValueError("zero_variance_tolerance must be finite and nonnegative")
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
        empirical_means = np.mean(features, axis=0)
        empirical_scales = np.std(features, axis=0)
        retained = (
            empirical_scales > self.zero_variance_tolerance
            if self.screen_zero_variance
            else np.ones(features.shape[1], dtype=bool)
        )
        if not np.any(retained):
            raise ValueError("all IBSD coordinates have zero training-sample variance")
        if self.standardize and np.any(
            empirical_scales[retained] <= self.zero_variance_tolerance
        ):
            raise ValueError(
                "standardization requires positive variance in every retained coordinate"
            )
        means = empirical_means if self.standardize else np.zeros(features.shape[1])
        safe_scales = (
            empirical_scales.copy() if self.standardize else np.ones(features.shape[1])
        )
        safe_scales[~retained] = 1.0
        design = features[:, retained]
        if self.standardize:
            design = (design - means[retained]) / safe_scales[retained]
        fitted = fit_ridge_logistic(
            design,
            target,
            ridge_penalty=self.ridge_penalty,
            tolerance=self.newton_tolerance,
            max_iter=self.newton_max_iter,
        )

        expanded_standardized = np.zeros(features.shape[1], dtype=np.float64)
        expanded_standardized[retained] = fitted.coef
        effective_coef = expanded_standardized / safe_scales
        effective_intercept = fitted.intercept - float(effective_coef @ means)

        self.feature_means_ = means
        self.feature_scales_ = safe_scales
        self.empirical_feature_means_ = empirical_means
        self.empirical_feature_scales_ = empirical_scales
        self.retained_feature_mask_ = retained
        self.standardized_coef_ = expanded_standardized.reshape(1, -1)
        self.standardized_intercept_ = np.asarray([fitted.intercept])
        self.coef_ = effective_coef.reshape(1, -1)
        self.intercept_ = np.asarray([effective_intercept])
        self.n_features_in_ = self.transformer_.n_features_in_
        self.n_ibsd_features_ = features.shape[1]
        self.n_retained_features_ = int(np.sum(retained))
        self.converged_ = bool(fitted.converged)
        self.diagnostics_ = {
            "representation": self.transformer_.diagnostics_,
            "n_retained_features": self.n_retained_features_,
            "n_dropped_zero_variance_features": int(np.sum(~retained)),
            "screen_zero_variance": bool(self.screen_zero_variance),
            "standardize": bool(self.standardize),
            "ridge_converged": fitted.converged,
            "ridge_iterations": fitted.n_iter,
            "ridge_gradient_norm": fitted.gradient_norm,
        }
        return self

    def decision_function(self, X: ArrayLike) -> np.ndarray:
        check_is_fitted(self, ["transformer_", "coef_", "intercept_"])
        return self.transformer_.transform(X) @ self.coef_[0] + self.intercept_[0]

    def predict_proba(self, X: ArrayLike) -> np.ndarray:
        positive = expit(self.decision_function(X))
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X: ArrayLike) -> np.ndarray:
        encoded = (self.decision_function(X) >= 0.0).astype(np.int64)
        return self.classes_[encoded]


class IBSDFeatureRidgeClassifier(ClassifierMixin, BaseEstimator):
    """Ridge logistic ablation on IBSD features without homogeneity grouping."""

    def __init__(
        self,
        *,
        C: float = 1.0,
        initial_basis_count: int = 4,
        growth_factor: int = 2,
        residual_tolerance: float = 1e-5,
        max_levels: int = 4,
        degree: int = 1,
        rcond: float = 1e-12,
        basis_strategy: str = "hierarchical",
        detail_coordinate_system: str = "pivoted",
        compute_operator_diagnostics: bool = False,
        max_iter: int = 2000,
        random_state: int | None = None,
    ) -> None:
        self.C = C
        self.initial_basis_count = initial_basis_count
        self.growth_factor = growth_factor
        self.residual_tolerance = residual_tolerance
        self.max_levels = max_levels
        self.degree = degree
        self.rcond = rcond
        self.basis_strategy = basis_strategy
        self.detail_coordinate_system = detail_coordinate_system
        self.compute_operator_diagnostics = compute_operator_diagnostics
        self.max_iter = max_iter
        self.random_state = random_state

    def fit(self, X: ArrayLike, y: ArrayLike) -> "IBSDFeatureRidgeClassifier":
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
        self.scaler_ = StandardScaler().fit(features)
        self.model_ = LogisticRegression(
            C=self.C,
            l1_ratio=0.0,
            solver="lbfgs",
            max_iter=self.max_iter,
            random_state=self.random_state,
        ).fit(self.scaler_.transform(features), target.astype(int))
        effective_coef = self.model_.coef_[0] / self.scaler_.scale_
        effective_intercept = self.model_.intercept_[0] - float(
            effective_coef @ self.scaler_.mean_
        )
        self.coef_ = effective_coef.reshape(1, -1)
        self.intercept_ = np.asarray([effective_intercept])
        self.n_features_in_ = self.transformer_.n_features_in_
        self.converged_ = bool(self.model_.n_iter_[0] < self.max_iter)
        return self

    def _features(self, X: ArrayLike) -> np.ndarray:
        check_is_fitted(self, ["transformer_", "model_", "scaler_"])
        return self.scaler_.transform(self.transformer_.transform(X))

    def predict_proba(self, X: ArrayLike) -> np.ndarray:
        return self.model_.predict_proba(self._features(X))

    def decision_function(self, X: ArrayLike) -> np.ndarray:
        check_is_fitted(self, ["transformer_", "coef_", "intercept_"])
        return self.transformer_.transform(X) @ self.coef_[0] + self.intercept_[0]

    def predict(self, X: ArrayLike) -> np.ndarray:
        return self.classes_[self.model_.predict(self._features(X))]
