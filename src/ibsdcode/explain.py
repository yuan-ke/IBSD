"""Intrinsic, exactly additive multilevel explanations for IBSD-family models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.utils.validation import check_is_fitted


FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class MultilevelExplanation:
    """Complete intrinsic explanation for a batch of images."""

    features: FloatArray
    level_contributions: FloatArray
    level_reconstructions: FloatArray
    evidence_maps: FloatArray
    intercept: float

    @property
    def decision_scores(self) -> FloatArray:
        return self.intercept + np.sum(self.level_contributions, axis=1)

    @property
    def cumulative_scores(self) -> FloatArray:
        return self.intercept + np.cumsum(self.level_contributions, axis=1)


def explain_multilevel(estimator, X: ArrayLike) -> MultilevelExplanation:
    """Return exact level contributions, reconstructions, and evidence maps.

    The spatial evidence maps are normalized so their pixel sum equals the
    corresponding scalar level contribution. Complete nonnegative B-splines
    use their spatial mass. Hierarchical contrast functions use normalized
    squared magnitude, which gives a unique energy-weighted allocation over
    the pixels where the detail direction is active.
    """

    check_is_fitted(estimator, attributes=["transformer_", "coef_", "intercept_"])
    transformer = estimator.transformer_
    check_is_fitted(transformer, attributes=["level_slices_", "bases_"])
    features = np.asarray(transformer.transform(X), dtype=np.float64)
    coefficients = np.asarray(estimator.coef_, dtype=np.float64).reshape(-1)
    if coefficients.shape != (features.shape[1],):
        raise ValueError("estimator coefficients do not match the IBSD representation")
    intercept = float(np.asarray(estimator.intercept_, dtype=np.float64).reshape(-1)[0])
    n_samples = features.shape[0]
    n_levels = transformer.n_levels_
    height, width = transformer.image_shape_
    contributions = np.empty((n_samples, n_levels), dtype=np.float64)
    reconstructions = np.empty((n_samples, n_levels, height, width), dtype=np.float64)
    evidence = np.empty_like(reconstructions)
    for level_index, (level_slice, basis) in enumerate(
        zip(transformer.level_slices_, transformer.bases_, strict=True)
    ):
        level_features = features[:, level_slice]
        level_coefficients = coefficients[level_slice]
        weighted = level_features * level_coefficients
        contributions[:, level_index] = np.sum(weighted, axis=1)
        reconstructions[:, level_index] = (
            level_features @ basis.design.T
        ).reshape(n_samples, height, width)
        if transformer.basis_strategy == "hierarchical":
            column_energy = np.sum(basis.design**2, axis=0)
            if np.any(column_energy <= np.finfo(np.float64).eps):
                raise RuntimeError("basis contains a zero-energy column")
            normalized_basis = basis.design**2 / column_energy
        else:
            column_mass = np.sum(basis.design, axis=0)
            if np.any(column_mass <= np.finfo(np.float64).eps):
                raise RuntimeError("basis contains a spatially massless column")
            normalized_basis = basis.design / column_mass
        evidence[:, level_index] = (
            weighted @ normalized_basis.T
        ).reshape(n_samples, height, width)
    return MultilevelExplanation(
        features=features,
        level_contributions=contributions,
        level_reconstructions=reconstructions,
        evidence_maps=evidence,
        intercept=intercept,
    )


def level_ablated_scores(explanation: MultilevelExplanation) -> FloatArray:
    """Return decision scores after removing each level, one at a time."""

    full = explanation.decision_scores[:, None]
    return full - explanation.level_contributions
