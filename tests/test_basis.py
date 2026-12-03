import numpy as np
import pytest

from ibsdcode.basis import (
    closest_factor_pair,
    hierarchical_spline_detail_bases,
    open_uniform_knots,
    tensor_product_basis,
    univariate_design,
)


@pytest.mark.parametrize(
    ("total", "expected"),
    [(1, (1, 1)), (4, (2, 2)), (8, (2, 4)), (16, (4, 4)), (32, (4, 8))],
)
def test_closest_factor_pair(total, expected):
    assert closest_factor_pair(total) == expected


def test_open_uniform_knots_are_clamped_and_have_expected_length():
    knots = open_uniform_knots(n_basis=5, degree=2)
    assert len(knots) == 5 + 2 + 1
    np.testing.assert_array_equal(knots[:3], 0.0)
    np.testing.assert_array_equal(knots[-3:], 1.0)
    assert np.all(np.diff(knots) >= 0)


def test_univariate_design_is_partition_of_unity():
    coordinates = np.linspace(0.0, 1.0, 17)
    design, _ = univariate_design(coordinates, n_basis=5, degree=2)
    assert design.shape == (17, 5)
    np.testing.assert_allclose(design.sum(axis=1), 1.0, atol=1e-14)
    assert np.all(design >= 0.0)


def test_tensor_basis_is_complete_and_uses_documented_order():
    basis = tensor_product_basis((5, 7), total_count=8, degree=1)
    assert basis.design.shape == (35, 8)
    assert (basis.row_count, basis.column_count) == (2, 4)
    np.testing.assert_allclose(basis.design.sum(axis=1), 1.0, atol=1e-14)

    row, _ = univariate_design(np.linspace(0.0, 1.0, 5), 2, 1)
    column, _ = univariate_design(np.linspace(0.0, 1.0, 7), 4, 1)
    expected_first_pixel = np.outer(row[0], column[0]).reshape(-1)
    np.testing.assert_allclose(basis.design[0], expected_first_pixel)


def test_basis_rejects_factorization_that_cannot_support_degree():
    with pytest.raises(ValueError, match="cannot support"):
        tensor_product_basis((8, 8), total_count=5, degree=1)


@pytest.mark.parametrize("coordinate_system", ["pivoted", "orthonormal"])
def test_hierarchical_details_have_requested_full_rank(coordinate_system):
    bases = hierarchical_spline_detail_bases(
        (16, 16),
        (4, 8, 16, 32),
        coordinate_system=coordinate_system,
    )
    combined = np.column_stack([basis.design for basis in bases])
    assert combined.shape == (256, 60)
    assert np.linalg.matrix_rank(combined, tol=1e-10) == 60
    assert [basis.total_count for basis in bases] == [4, 8, 16, 32]
    np.testing.assert_allclose(
        np.linalg.norm(combined, axis=0) / np.sqrt(256),
        1.0,
        atol=1e-14,
    )


def test_hierarchical_details_are_deterministic_and_cross_level_orthogonal():
    first = hierarchical_spline_detail_bases((12, 14), (4, 8, 16, 32))
    second = hierarchical_spline_detail_bases((12, 14), (4, 8, 16, 32))
    for left, right in zip(first, second, strict=True):
        np.testing.assert_array_equal(left.design, right.design)
    for later in range(1, len(first)):
        preceding = np.column_stack(
            [basis.design for basis in first[:later]]
        )
        np.testing.assert_allclose(
            preceding.T @ first[later].design,
            0.0,
            atol=1e-12,
        )

