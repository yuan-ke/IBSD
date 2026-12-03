"""Shared iterative B-spline representation used by IBSD classifiers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from .basis import (
    SplineDetailBasis,
    TensorBasis,
    hierarchical_spline_detail_bases,
    tensor_product_basis,
)


FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class RepresentationDiagnostics:
    """Immutable summary of a fitted IBSD representation."""

    n_samples: int
    image_shape: tuple[int, int]
    n_levels: int
    basis_counts: tuple[int, ...]
    factor_shapes: tuple[tuple[int, int], ...]
    n_features_out: int
    residual_tolerance: float
    stopping_reached: bool
    max_training_l1_ratio: tuple[float, ...]
    basis_strategy: str
    detail_coordinate_system: str | None
    feature_rank: int | None
    feature_condition_number: float | None


def _as_image_batch(X: ArrayLike) -> FloatArray:
    array = np.asarray(X, dtype=np.float64)
    if array.ndim != 3:
        raise ValueError(
            "X must be a three-dimensional grayscale image array with shape "
            "(n_images, height, width)"
        )
    if array.shape[0] < 1:
        raise ValueError("X must contain at least one image")
    if array.shape[1] < 2 or array.shape[2] < 2:
        raise ValueError("each image dimension must be at least two")
    if not np.isfinite(array).all():
        raise ValueError("X must contain only finite values")
    return array


def _normalized_l1(residual: FloatArray, original: FloatArray) -> FloatArray:
    numerator = np.sum(np.abs(residual), axis=1)
    denominator = np.sum(np.abs(original), axis=1)
    zero_original = denominator <= np.finfo(np.float64).eps
    ratios = np.empty_like(numerator)
    ratios[~zero_original] = numerator[~zero_original] / denominator[~zero_original]
    ratios[zero_original] = np.where(
        numerator[zero_original] <= np.finfo(np.float64).eps, 0.0, np.inf
    )
    return ratios


class IBSDTransformer(TransformerMixin, BaseEstimator):
    """Convert grayscale images to iterative tensor B-spline coefficients.

    Parameters
    ----------
    initial_basis_count:
        Total number of bivariate basis columns at level one.
    growth_factor:
        Multiplicative increase in total basis columns at each level.
    residual_tolerance:
        Common normalized L1 residual threshold used to stop training.
    max_levels:
        Safety bound on the number of fitted representation levels.
    degree:
        Degree of each univariate open-uniform B-spline basis.
    rcond:
        Relative singular-value cutoff used by the Moore-Penrose pseudoinverse.
    basis_strategy:
        ``"hierarchical"`` (the default) retains only new spline directions at
        each level. ``"complete"`` preserves the original overlapping tensor
        bases for backward-compatible investigations.
    detail_coordinate_system:
        Coordinates used for hierarchical details: normalized pivoted spline
        columns or orthonormal pivoted-QR coordinates.
    compute_operator_diagnostics:
        Whether to form the exact pixel-to-feature operator and report its
        numerical rank and condition number. This is intended for audits.
    """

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

    def _validate_parameters(self) -> None:
        integer_parameters = {
            "initial_basis_count": self.initial_basis_count,
            "growth_factor": self.growth_factor,
            "max_levels": self.max_levels,
            "degree": self.degree,
        }
        for name, value in integer_parameters.items():
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise TypeError(f"{name} must be an integer")
        if self.initial_basis_count < 1:
            raise ValueError("initial_basis_count must be positive")
        if self.growth_factor < 2:
            raise ValueError("growth_factor must be at least two")
        if self.max_levels < 1:
            raise ValueError("max_levels must be positive")
        if self.degree < 0:
            raise ValueError("degree must be nonnegative")
        if not np.isfinite(self.residual_tolerance) or self.residual_tolerance <= 0:
            raise ValueError("residual_tolerance must be finite and positive")
        if not np.isfinite(self.rcond) or self.rcond <= 0:
            raise ValueError("rcond must be finite and positive")
        if self.basis_strategy not in {"complete", "hierarchical"}:
            raise ValueError("basis_strategy must be 'complete' or 'hierarchical'")
        if self.detail_coordinate_system not in {"pivoted", "orthonormal"}:
            raise ValueError(
                "detail_coordinate_system must be 'pivoted' or 'orthonormal'"
            )
        if not isinstance(self.compute_operator_diagnostics, (bool, np.bool_)):
            raise TypeError("compute_operator_diagnostics must be boolean")

    def _fit_core(self, X: FloatArray) -> FloatArray:
        self.image_shape_ = (int(X.shape[1]), int(X.shape[2]))
        original = X.reshape(X.shape[0], -1)
        residual = original.copy()

        bases: list[TensorBasis | SplineDetailBasis] = []
        pseudoinverses: list[FloatArray] = []
        feature_blocks: list[FloatArray] = []
        l1_ratios: list[FloatArray] = []
        l2_norms: list[FloatArray] = []

        requested_counts = tuple(
            int(self.initial_basis_count * self.growth_factor**level_index)
            for level_index in range(self.max_levels)
        )
        if self.basis_strategy == "hierarchical":
            feasible_counts: list[int] = []
            cumulative_count = 0
            for count in requested_counts:
                if cumulative_count + count > original.shape[1]:
                    break
                feasible_counts.append(count)
                cumulative_count += count
            if not feasible_counts:
                raise ValueError(
                    "the first hierarchical level exceeds the image-grid dimension"
                )
            available_bases: tuple[TensorBasis | SplineDetailBasis, ...] = (
                hierarchical_spline_detail_bases(
                    self.image_shape_,
                    tuple(feasible_counts),
                    degree=self.degree,
                    coordinate_system=self.detail_coordinate_system,
                    rcond=self.rcond,
                )
            )
        else:
            available_bases = tuple(
                tensor_product_basis(
                    self.image_shape_, total_count=count, degree=self.degree
                )
                for count in requested_counts
            )

        stopping_reached = False
        residual_operator = (
            np.eye(original.shape[1], dtype=np.float64)
            if self.compute_operator_diagnostics
            else None
        )
        feature_operators: list[FloatArray] = []
        for basis in available_bases:
            pseudoinverse = np.linalg.pinv(basis.design, rcond=self.rcond)
            if residual_operator is not None:
                feature_operators.append(residual_operator @ pseudoinverse.T)
            coefficients = residual @ pseudoinverse.T
            residual = residual - coefficients @ basis.design.T
            if residual_operator is not None:
                residual_operator = residual_operator @ (
                    np.eye(original.shape[1], dtype=np.float64)
                    - pseudoinverse.T @ basis.design.T
                )

            bases.append(basis)
            pseudoinverses.append(np.asarray(pseudoinverse, dtype=np.float64))
            feature_blocks.append(np.asarray(coefficients, dtype=np.float64))
            l1_ratios.append(_normalized_l1(residual, original))
            l2_norms.append(np.linalg.norm(residual, axis=1))

            if np.all(l1_ratios[-1] < self.residual_tolerance):
                stopping_reached = True
                break

        self.bases_ = tuple(bases)
        self.basis_matrices_ = tuple(basis.design for basis in bases)
        self.basis_pseudoinverses_ = tuple(pseudoinverses)
        self.n_levels_ = len(bases)
        self.basis_counts_ = tuple(basis.total_count for basis in bases)
        self.factor_shapes_ = tuple(
            (basis.row_count, basis.column_count) for basis in bases
        )
        self.level_slices_ = self._make_level_slices(self.basis_counts_)
        self.n_features_out_ = int(sum(self.basis_counts_))
        self.training_l1_ratios_ = np.column_stack(l1_ratios)
        self.training_l2_norms_ = np.column_stack(l2_norms)
        self.max_training_l1_ratio_ = np.max(self.training_l1_ratios_, axis=0)
        self.stopping_reached_ = stopping_reached
        self.n_features_in_ = int(original.shape[1])
        if feature_operators:
            feature_operator = np.concatenate(feature_operators, axis=1)
            singular_values = np.linalg.svd(feature_operator, compute_uv=False)
            threshold = self.rcond * singular_values[0] if singular_values.size else 0.0
            self.feature_operator_ = feature_operator
            self.feature_rank_ = int(np.sum(singular_values > threshold))
            positive = singular_values[singular_values > threshold]
            self.feature_condition_number_ = float(
                positive[0] / positive[-1] if positive.size else np.inf
            )
        else:
            self.feature_operator_ = None
            self.feature_rank_ = None
            self.feature_condition_number_ = None
        self.diagnostics_ = RepresentationDiagnostics(
            n_samples=int(X.shape[0]),
            image_shape=self.image_shape_,
            n_levels=self.n_levels_,
            basis_counts=self.basis_counts_,
            factor_shapes=self.factor_shapes_,
            n_features_out=self.n_features_out_,
            residual_tolerance=float(self.residual_tolerance),
            stopping_reached=stopping_reached,
            max_training_l1_ratio=tuple(
                float(value) for value in self.max_training_l1_ratio_
            ),
            basis_strategy=self.basis_strategy,
            detail_coordinate_system=(
                self.detail_coordinate_system
                if self.basis_strategy == "hierarchical"
                else None
            ),
            feature_rank=self.feature_rank_,
            feature_condition_number=self.feature_condition_number_,
        )
        return np.concatenate(feature_blocks, axis=1)

    @staticmethod
    def _make_level_slices(counts: tuple[int, ...]) -> tuple[slice, ...]:
        slices: list[slice] = []
        start = 0
        for count in counts:
            stop = start + count
            slices.append(slice(start, stop))
            start = stop
        return tuple(slices)

    def fit(self, X: ArrayLike, y: ArrayLike | None = None) -> "IBSDTransformer":
        """Fit the common training-derived representation depth."""

        del y
        self._validate_parameters()
        images = _as_image_batch(X)
        self._fit_core(images)
        return self

    def fit_transform(
        self,
        X: ArrayLike,
        y: ArrayLike | None = None,
        **fit_params: object,
    ) -> FloatArray:
        """Fit and return the training representations without duplicate work."""

        del y
        if fit_params:
            unexpected = ", ".join(sorted(fit_params))
            raise TypeError(f"unexpected fit parameters: {unexpected}")
        self._validate_parameters()
        images = _as_image_batch(X)
        return self._fit_core(images)

    def _decompose_fixed(self, X: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
        original = X.reshape(X.shape[0], -1)
        residual = original.copy()
        blocks: list[FloatArray] = []
        l1_ratios: list[FloatArray] = []
        l2_norms: list[FloatArray] = []

        for basis, pseudoinverse in zip(
            self.bases_, self.basis_pseudoinverses_, strict=True
        ):
            coefficients = residual @ pseudoinverse.T
            residual = residual - coefficients @ basis.design.T
            blocks.append(np.asarray(coefficients, dtype=np.float64))
            l1_ratios.append(_normalized_l1(residual, original))
            l2_norms.append(np.linalg.norm(residual, axis=1))

        return (
            np.concatenate(blocks, axis=1),
            np.column_stack(l1_ratios),
            np.column_stack(l2_norms),
        )

    def _validate_transform_input(self, X: ArrayLike) -> FloatArray:
        check_is_fitted(self, attributes=["bases_", "n_levels_", "image_shape_"])
        images = _as_image_batch(X)
        if images.shape[1:] != self.image_shape_:
            raise ValueError(
                f"X has image shape {images.shape[1:]}, but the transformer was "
                f"fitted on {self.image_shape_}"
            )
        return images

    def transform(self, X: ArrayLike) -> FloatArray:
        """Transform images using the training-selected levels and bases."""

        images = self._validate_transform_input(X)
        features, _, _ = self._decompose_fixed(images)
        return features

    def residual_diagnostics(self, X: ArrayLike) -> tuple[FloatArray, FloatArray]:
        """Return per-image L1 ratios and L2 residual norms after each level."""

        images = self._validate_transform_input(X)
        _, l1_ratios, l2_norms = self._decompose_fixed(images)
        return l1_ratios, l2_norms

    def reconstruct(self, X: ArrayLike) -> FloatArray:
        """Reconstruct images from all fitted coefficient blocks."""

        images = self._validate_transform_input(X)
        features, _, _ = self._decompose_fixed(images)
        reconstructed = np.zeros(
            (images.shape[0], self.image_shape_[0] * self.image_shape_[1]),
            dtype=np.float64,
        )
        for level_slice, basis in zip(self.level_slices_, self.bases_, strict=True):
            reconstructed += features[:, level_slice] @ basis.design.T
        return reconstructed.reshape((images.shape[0], *self.image_shape_))

    def get_feature_names_out(self, input_features: ArrayLike | None = None) -> NDArray[np.object_]:
        """Return stable names for concatenated level coefficients."""

        del input_features
        check_is_fitted(self, attributes=["basis_counts_"])
        names = [
            f"level_{level}_coef_{coefficient}"
            for level, count in enumerate(self.basis_counts_, start=1)
            for coefficient in range(count)
        ]
        return np.asarray(names, dtype=object)

