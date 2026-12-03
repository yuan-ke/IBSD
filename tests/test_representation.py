import pickle

import numpy as np
import pytest
from sklearn.base import clone

from ibsdcode import IBSDTransformer


def smooth_images(n=6, height=8, width=8, seed=19):
    rng = np.random.default_rng(seed)
    rows = np.linspace(0.0, 1.0, height)
    columns = np.linspace(0.0, 1.0, width)
    rr, cc = np.meshgrid(rows, columns, indexing="ij")
    images = []
    for _ in range(n):
        a, b, c = rng.normal(size=3)
        images.append(a + b * rr + c * cc + 0.01 * rng.normal(size=(height, width)))
    return np.asarray(images)


def test_first_level_matches_direct_least_squares():
    X = smooth_images(n=4)
    transformer = IBSDTransformer(max_levels=2, residual_tolerance=1e-14)
    features = transformer.fit_transform(X)
    design = transformer.basis_matrices_[0]
    expected, *_ = np.linalg.lstsq(design, X.reshape(4, -1).T, rcond=1e-12)
    first_level = features[:, transformer.level_slices_[0]]
    np.testing.assert_allclose(first_level, expected.T, atol=1e-10, rtol=1e-10)


def test_l2_residual_norm_is_nonincreasing():
    X = smooth_images(n=7)
    transformer = IBSDTransformer(max_levels=4, residual_tolerance=1e-14)
    transformer.fit(X)
    differences = np.diff(transformer.training_l2_norms_, axis=1)
    assert np.all(differences <= 1e-10)


def test_fit_transform_matches_separate_fit_and_transform():
    X = smooth_images(n=5)
    first = IBSDTransformer(max_levels=3, residual_tolerance=1e-12)
    second = clone(first)
    together = first.fit_transform(X)
    separate = second.fit(X).transform(X)
    np.testing.assert_allclose(together, separate, atol=1e-12)


def test_zero_images_reach_common_stopping_rule_at_first_level():
    X = np.zeros((3, 6, 6))
    transformer = IBSDTransformer(max_levels=5).fit(X)
    assert transformer.stopping_reached_
    assert transformer.n_levels_ == 1
    assert transformer.n_features_out_ == 4
    np.testing.assert_array_equal(transformer.training_l1_ratios_, 0.0)


def test_training_selected_depth_is_fixed_for_new_images():
    train = np.zeros((3, 6, 6))
    test = smooth_images(n=2, height=6, width=6)
    transformer = IBSDTransformer(max_levels=5).fit(train)
    fitted_state = (
        transformer.n_levels_,
        transformer.basis_counts_,
        transformer.factor_shapes_,
    )
    transformed = transformer.transform(test)
    assert transformed.shape == (2, 4)
    assert fitted_state == (
        transformer.n_levels_,
        transformer.basis_counts_,
        transformer.factor_shapes_,
    )


def test_reconstruction_matches_original_minus_final_residual():
    X = smooth_images(n=3)
    transformer = IBSDTransformer(max_levels=3, residual_tolerance=1e-14).fit(X)
    reconstructed = transformer.reconstruct(X)
    _, l2_norms = transformer.residual_diagnostics(X)
    final_residual_norm = np.linalg.norm((X - reconstructed).reshape(3, -1), axis=1)
    np.testing.assert_allclose(final_residual_norm, l2_norms[:, -1], atol=1e-10)


def test_feature_names_align_with_feature_count():
    transformer = IBSDTransformer(max_levels=3, residual_tolerance=1e-14).fit(
        smooth_images(n=3)
    )
    names = transformer.get_feature_names_out()
    assert len(names) == transformer.n_features_out_
    assert names[0] == "level_1_coef_0"
    assert names[-1].startswith(f"level_{transformer.n_levels_}_coef_")


def test_pickle_round_trip_preserves_transformation():
    X = smooth_images(n=4)
    transformer = IBSDTransformer(max_levels=2, residual_tolerance=1e-14).fit(X)
    restored = pickle.loads(pickle.dumps(transformer))
    np.testing.assert_allclose(transformer.transform(X), restored.transform(X))


@pytest.mark.parametrize(
    "bad_X",
    [
        np.zeros((4, 8)),
        np.zeros((0, 8, 8)),
        np.zeros((2, 1, 8)),
        np.full((2, 8, 8), np.nan),
    ],
)
def test_invalid_image_batches_are_rejected(bad_X):
    with pytest.raises(ValueError):
        IBSDTransformer().fit(bad_X)


def test_transform_rejects_different_image_shape():
    transformer = IBSDTransformer(max_levels=1).fit(smooth_images(n=3))
    with pytest.raises(ValueError, match="image shape"):
        transformer.transform(np.zeros((2, 7, 8)))


@pytest.mark.parametrize("coordinate_system", ["pivoted", "orthonormal"])
def test_hierarchical_representation_is_identified(coordinate_system):
    X = smooth_images(n=5, height=16, width=16)
    transformer = IBSDTransformer(
        max_levels=4,
        residual_tolerance=1e-14,
        basis_strategy="hierarchical",
        detail_coordinate_system=coordinate_system,
        compute_operator_diagnostics=True,
    ).fit(X)
    assert transformer.n_features_out_ == 60
    assert transformer.feature_rank_ == 60
    assert np.isfinite(transformer.feature_condition_number_)
    assert transformer.feature_condition_number_ < 4.0


def test_hierarchical_reconstruction_matches_terminal_residual():
    X = smooth_images(n=4, height=16, width=16)
    transformer = IBSDTransformer(
        max_levels=4,
        residual_tolerance=1e-14,
        basis_strategy="hierarchical",
        compute_operator_diagnostics=True,
    ).fit(X)
    reconstructed = transformer.reconstruct(X)
    _, l2_norms = transformer.residual_diagnostics(X)
    observed = np.linalg.norm((X - reconstructed).reshape(4, -1), axis=1)
    np.testing.assert_allclose(observed, l2_norms[:, -1], atol=1e-10)


def test_hierarchical_pivoted_basis_is_the_default():
    transformer = IBSDTransformer(max_levels=4, residual_tolerance=1e-14).fit(
        smooth_images(n=3, height=16, width=16)
    )
    assert transformer.basis_strategy == "hierarchical"
    assert transformer.detail_coordinate_system == "pivoted"
    assert transformer.basis_counts_ == (4, 8, 16, 32)


def test_hierarchical_depth_is_limited_by_pixel_dimension():
    transformer = IBSDTransformer(max_levels=7, residual_tolerance=1e-14).fit(
        smooth_images(n=3, height=6, width=6)
    )
    assert transformer.basis_counts_ == (4, 8, 16)
    assert transformer.n_features_out_ == 28

