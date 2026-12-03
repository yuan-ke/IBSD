"""B-spline basis construction for the IBSD image representation."""

from __future__ import annotations

from dataclasses import dataclass
from math import isqrt

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import BSpline
from scipy.linalg import qr


FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class TensorBasis:
    """A complete tensor-product basis for one decomposition level."""

    total_count: int
    row_count: int
    column_count: int
    degree: int
    row_knots: FloatArray
    column_knots: FloatArray
    design: FloatArray


@dataclass(frozen=True)
class SplineDetailBasis:
    """Identifiable spline directions added at one hierarchical level."""

    total_count: int
    row_count: int
    column_count: int
    degree: int
    row_knots: FloatArray
    column_knots: FloatArray
    candidate_count: int
    coordinate_system: str
    design: FloatArray
    condition_number: float


def closest_factor_pair(total_count: int) -> tuple[int, int]:
    """Return the closest exact factor pair with the smaller factor first."""

    if isinstance(total_count, bool) or not isinstance(total_count, (int, np.integer)):
        raise TypeError("total_count must be an integer")
    if total_count < 1:
        raise ValueError("total_count must be positive")

    for smaller in range(isqrt(int(total_count)), 0, -1):
        if total_count % smaller == 0:
            return smaller, int(total_count) // smaller
    raise RuntimeError("positive integers always have an exact factorization")


def open_uniform_knots(n_basis: int, degree: int) -> FloatArray:
    """Construct a clamped open-uniform knot vector on the unit interval."""

    if isinstance(n_basis, bool) or not isinstance(n_basis, (int, np.integer)):
        raise TypeError("n_basis must be an integer")
    if isinstance(degree, bool) or not isinstance(degree, (int, np.integer)):
        raise TypeError("degree must be an integer")
    if degree < 0:
        raise ValueError("degree must be nonnegative")
    if n_basis < degree + 1:
        raise ValueError(
            f"n_basis={n_basis} cannot support spline degree={degree}; "
            f"at least {degree + 1} basis functions are required"
        )

    n_interior = int(n_basis) - int(degree) - 1
    if n_interior:
        interior = np.linspace(0.0, 1.0, n_interior + 2, dtype=np.float64)[1:-1]
    else:
        interior = np.empty(0, dtype=np.float64)
    return np.concatenate(
        (
            np.zeros(degree + 1, dtype=np.float64),
            interior,
            np.ones(degree + 1, dtype=np.float64),
        )
    )


def univariate_design(
    coordinates: NDArray[np.floating] | list[float],
    n_basis: int,
    degree: int,
) -> tuple[FloatArray, FloatArray]:
    """Evaluate an open-uniform B-spline basis on coordinates in ``[0, 1]``."""

    x = np.asarray(coordinates, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError("coordinates must be one-dimensional")
    if not np.isfinite(x).all():
        raise ValueError("coordinates must be finite")
    if np.any((x < 0.0) | (x > 1.0)):
        raise ValueError("coordinates must lie in [0, 1]")

    knots = open_uniform_knots(n_basis, degree)
    design = BSpline.design_matrix(x, knots, degree, extrapolate=False).toarray()
    return np.asarray(design, dtype=np.float64), knots


def tensor_product_basis(
    image_shape: tuple[int, int],
    total_count: int,
    degree: int = 1,
) -> TensorBasis:
    """Build a complete row-by-column tensor-product B-spline basis."""

    if len(image_shape) != 2:
        raise ValueError("image_shape must contain exactly (height, width)")
    height, width = image_shape
    if height < 2 or width < 2:
        raise ValueError("each image dimension must be at least two")

    row_count, column_count = closest_factor_pair(total_count)
    if row_count < degree + 1 or column_count < degree + 1:
        raise ValueError(
            f"factorization {row_count} x {column_count} for total_count={total_count} "
            f"cannot support spline degree={degree}"
        )

    row_coordinates = np.linspace(0.0, 1.0, height, dtype=np.float64)
    column_coordinates = np.linspace(0.0, 1.0, width, dtype=np.float64)
    row_design, row_knots = univariate_design(row_coordinates, row_count, degree)
    column_design, column_knots = univariate_design(
        column_coordinates, column_count, degree
    )

    design = np.einsum(
        "ia,jb->ijab", row_design, column_design, optimize=True
    ).reshape(height * width, row_count * column_count)

    return TensorBasis(
        total_count=int(total_count),
        row_count=row_count,
        column_count=column_count,
        degree=int(degree),
        row_knots=row_knots,
        column_knots=column_knots,
        design=np.asarray(design, dtype=np.float64),
    )


def _candidate_shape_sequence(
    image_shape: tuple[int, int],
    detail_counts: tuple[int, ...],
    degree: int,
) -> tuple[tuple[int, int], ...]:
    """Choose nested tensor dimensions containing enough new directions."""

    height, width = image_shape
    minimum = degree + 1
    previous_row = minimum
    previous_column = minimum
    cumulative = 0
    shapes: list[tuple[int, int]] = []
    image_aspect = height / width
    for detail_count in detail_counts:
        cumulative += detail_count
        candidates: list[tuple[tuple[float, float, int, int], tuple[int, int]]] = []
        for row_count in range(previous_row, height + 1):
            for column_count in range(previous_column, width + 1):
                candidate_count = row_count * column_count
                if candidate_count < cumulative:
                    continue
                aspect = row_count / column_count
                score = (
                    float(candidate_count - cumulative),
                    abs(float(np.log(aspect / image_aspect))),
                    row_count + column_count,
                    row_count,
                )
                candidates.append((score, (row_count, column_count)))
        if not candidates:
            raise ValueError(
                "the requested hierarchical detail counts exceed the image-grid "
                f"dimension for image_shape={image_shape}"
            )
        _, selected = min(candidates, key=lambda item: item[0])
        shapes.append(selected)
        previous_row, previous_column = selected
    return tuple(shapes)


def _nested_interior_sequence(n_knots: int) -> FloatArray:
    """Return a deterministic nested sequence of dyadic interior knots."""

    points: list[float] = []
    denominator = 2
    while len(points) < n_knots:
        points.extend(
            numerator / denominator
            for numerator in range(1, denominator, 2)
        )
        denominator *= 2
    return np.asarray(points[:n_knots], dtype=np.float64)


def _knots_from_nested_sequence(
    interior_sequence: FloatArray,
    n_basis: int,
    degree: int,
) -> FloatArray:
    n_interior = n_basis - degree - 1
    interior = np.sort(interior_sequence[:n_interior])
    return np.concatenate(
        (
            np.zeros(degree + 1, dtype=np.float64),
            interior,
            np.ones(degree + 1, dtype=np.float64),
        )
    )


def _standardize_column_signs(matrix: FloatArray) -> FloatArray:
    result = np.asarray(matrix, dtype=np.float64).copy()
    for column in range(result.shape[1]):
        pivot = int(np.argmax(np.abs(result[:, column])))
        if result[pivot, column] < 0:
            result[:, column] *= -1.0
    return result


def hierarchical_spline_detail_bases(
    image_shape: tuple[int, int],
    detail_counts: tuple[int, ...],
    *,
    degree: int = 1,
    coordinate_system: str = "pivoted",
    rcond: float = 1e-12,
) -> tuple[SplineDetailBasis, ...]:
    """Construct deterministic, linearly independent multilevel spline details.

    Candidate tensor-product spline spaces are nested through knot insertion.
    At each level, their columns are projected off all previously retained
    directions. ``pivoted`` retains normalized residualized B-spline columns;
    ``orthonormal`` uses the corresponding pivoted QR coordinates. In both
    cases, columns have unit norm under the normalized empirical grid norm.
    """

    if coordinate_system not in {"pivoted", "orthonormal"}:
        raise ValueError("coordinate_system must be 'pivoted' or 'orthonormal'")
    if not detail_counts or any(count < 1 for count in detail_counts):
        raise ValueError("detail_counts must contain positive integers")
    if not np.isfinite(rcond) or rcond <= 0:
        raise ValueError("rcond must be finite and positive")

    height, width = image_shape
    shapes = _candidate_shape_sequence(image_shape, detail_counts, degree)
    max_row_interior = max(row for row, _ in shapes) - degree - 1
    max_column_interior = max(column for _, column in shapes) - degree - 1
    row_sequence = _nested_interior_sequence(max_row_interior)
    column_sequence = _nested_interior_sequence(max_column_interior)
    row_coordinates = np.linspace(0.0, 1.0, height, dtype=np.float64)
    column_coordinates = np.linspace(0.0, 1.0, width, dtype=np.float64)

    prior = np.empty((height * width, 0), dtype=np.float64)
    result: list[SplineDetailBasis] = []
    for detail_count, (row_count, column_count) in zip(
        detail_counts, shapes, strict=True
    ):
        row_knots = _knots_from_nested_sequence(
            row_sequence, row_count, degree
        )
        column_knots = _knots_from_nested_sequence(
            column_sequence, column_count, degree
        )
        row_design = BSpline.design_matrix(
            row_coordinates, row_knots, degree, extrapolate=False
        ).toarray()
        column_design = BSpline.design_matrix(
            column_coordinates, column_knots, degree, extrapolate=False
        ).toarray()
        candidate = np.einsum(
            "ia,jb->ijab", row_design, column_design, optimize=True
        ).reshape(height * width, row_count * column_count)
        projected = candidate - prior @ (prior.T @ candidate)
        q_matrix, r_matrix, pivots = qr(
            projected, mode="economic", pivoting=True, check_finite=False
        )
        diagonal = np.abs(np.diag(r_matrix))
        scale = float(diagonal[0]) if diagonal.size else 0.0
        available_rank = int(np.sum(diagonal > rcond * max(scale, 1.0)))
        if available_rank < detail_count:
            raise RuntimeError(
                f"level provides only {available_rank} new spline directions, "
                f"but {detail_count} were requested"
            )

        if coordinate_system == "orthonormal":
            design = q_matrix[:, :detail_count]
        else:
            design = projected[:, pivots[:detail_count]]
            norms = np.linalg.norm(design, axis=0)
            design = design / norms
        design *= np.sqrt(height * width)
        design = _standardize_column_signs(design)
        detail_q, _ = np.linalg.qr(design, mode="reduced")
        detail_q = _standardize_column_signs(detail_q)
        prior = np.column_stack((prior, detail_q))
        prior, _ = np.linalg.qr(prior, mode="reduced")
        prior = _standardize_column_signs(prior)

        result.append(
            SplineDetailBasis(
                total_count=int(detail_count),
                row_count=int(row_count),
                column_count=int(column_count),
                degree=int(degree),
                row_knots=np.asarray(row_knots, dtype=np.float64),
                column_knots=np.asarray(column_knots, dtype=np.float64),
                candidate_count=int(row_count * column_count),
                coordinate_system=coordinate_system,
                design=np.asarray(design, dtype=np.float64),
                condition_number=float(np.linalg.cond(design)),
            )
        )
    return tuple(result)

