"""Fusion homogeneity-pursuit IBSD classifier."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ._homogeneity_base import HomogeneityIBSDClassifier, IntArray
from .fusion import fused_groups


class FIBSDClassifier(HomogeneityIBSDClassifier):
    """IBSD with within-level fusion-based homogeneity detection."""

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
        fusion_penalty: float = 0.05,
        final_ridge_penalty: float = 0.01,
        newton_tolerance: float = 1e-8,
        newton_max_iter: int = 100,
        fusion_rho: float = 1.0,
        fusion_tolerance: float = 1e-7,
        fusion_max_iter: int = 2000,
        group_tolerance: float = 1e-5,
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
        self.fusion_penalty = fusion_penalty
        self.fusion_rho = fusion_rho
        self.fusion_tolerance = fusion_tolerance
        self.fusion_max_iter = fusion_max_iter
        self.group_tolerance = group_tolerance

    def _validate_detector_parameters(self) -> None:
        for name in ("fusion_rho", "fusion_tolerance"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("fusion_penalty", "group_tolerance"):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if isinstance(self.fusion_max_iter, bool) or not isinstance(
            self.fusion_max_iter, (int, np.integer)
        ):
            raise TypeError("fusion_max_iter must be an integer")
        if self.fusion_max_iter < 1:
            raise ValueError("fusion_max_iter must be positive")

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
        fusion_fits = []
        for level_slice in level_slices:
            level_indices = retained_indices[
                (retained_indices >= level_slice.start)
                & (retained_indices < level_slice.stop)
            ]
            if level_indices.size == 0:
                groups_by_level.append(())
                continue
            local_coef = preliminary_coef[retained_positions[level_indices]]
            local_groups, fusion_fit = fused_groups(
                local_coef,
                penalty=self.fusion_penalty,
                rho=self.fusion_rho,
                tolerance=self.fusion_tolerance,
                max_iter=self.fusion_max_iter,
                group_tolerance=self.group_tolerance,
            )
            global_groups = tuple(level_indices[group] for group in local_groups)
            groups.extend(global_groups)
            groups_by_level.append(global_groups)
            fusion_fits.append(fusion_fit)
        converged = all(fit.converged for fit in fusion_fits)
        return (
            tuple(groups),
            tuple(groups_by_level),
            converged,
            {
                "homogeneity_detector": "fused_denoising",
                "fusion_converged": converged,
                "fusion_iterations": tuple(fit.n_iter for fit in fusion_fits),
            },
        )


# Backward-compatible alias for historical scripts and saved protocols.
RHIBSDClassifier = FIBSDClassifier
