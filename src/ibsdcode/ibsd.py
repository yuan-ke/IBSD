"""Change-point homogeneity-pursuit IBSD classifier."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ._homogeneity_base import HomogeneityIBSDClassifier, IntArray
from .segmentation import binary_segmentation_groups


class CIBSDClassifier(HomogeneityIBSDClassifier):
    """IBSD with within-level change-point homogeneity detection.

    C-IBSD shares feature standardization, the preliminary ridge-logistic fit,
    grouped-feature construction, and the final ridge-logistic refit with
    F-IBSD. Its only methodological difference is that homogeneous groups are
    detected by recursive binary segmentation rather than fused denoising.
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
        zero_variance_tolerance: float = 1e-12,
        initial_ridge_penalty: float = 0.01,
        segmentation_delta: float = 0.01,
        final_ridge_penalty: float = 0.01,
        newton_tolerance: float = 1e-8,
        newton_max_iter: int = 100,
    ) -> None:
        super().__init__(
            initial_basis_count=initial_basis_count,
            growth_factor=growth_factor,
            residual_tolerance=residual_tolerance,
            max_levels=max_levels,
            degree=degree,
            rcond=rcond,
            basis_strategy=basis_strategy,
            detail_coordinate_system=detail_coordinate_system,
            compute_operator_diagnostics=compute_operator_diagnostics,
            zero_variance_tolerance=zero_variance_tolerance,
            initial_ridge_penalty=initial_ridge_penalty,
            final_ridge_penalty=final_ridge_penalty,
            newton_tolerance=newton_tolerance,
            newton_max_iter=newton_max_iter,
        )
        self.segmentation_delta = segmentation_delta

    def _validate_detector_parameters(self) -> None:
        if not np.isfinite(self.segmentation_delta) or self.segmentation_delta < 0:
            raise ValueError("segmentation_delta must be finite and nonnegative")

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
        groups: list[IntArray] = []
        groups_by_level: list[tuple[IntArray, ...]] = []
        for level_slice in level_slices:
            level_indices = retained_indices[
                (retained_indices >= level_slice.start)
                & (retained_indices < level_slice.stop)
            ]
            if level_indices.size == 0:
                groups_by_level.append(())
                continue
            local_coef = preliminary_coef[retained_positions[level_indices]]
            local_groups = binary_segmentation_groups(
                local_coef, threshold=self.segmentation_delta
            )
            global_groups = tuple(level_indices[group] for group in local_groups)
            groups.extend(global_groups)
            groups_by_level.append(global_groups)
        return (
            tuple(groups),
            tuple(groups_by_level),
            True,
            {
                "homogeneity_detector": "binary_segmentation",
                "segmentation_delta": float(self.segmentation_delta),
            },
        )


# Backward-compatible alias for historical scripts and saved protocols.
IBSDClassifier = CIBSDClassifier
