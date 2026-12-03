import numpy as np
import pytest

from ibsdcode.simulations import (
    generate_coefficient_simulation,
    generate_identified_logistic_simulation,
    generate_shape_simulation,
)
from ibsdcode import IBSDTransformer


def test_coefficient_simulation_is_deterministic_and_balanced():
    kwargs = dict(seed=7, n_train_per_class=6, n_test_per_class=8, image_shape=(8, 8))
    first = generate_coefficient_simulation(**kwargs, scenario="grouped")
    second = generate_coefficient_simulation(**kwargs, scenario="grouped")
    np.testing.assert_array_equal(first.X_train, second.X_train)
    np.testing.assert_array_equal(first.X_tests["clean"], second.X_tests["clean"])
    np.testing.assert_array_equal(np.bincount(first.y_train), [6, 6])
    np.testing.assert_array_equal(np.bincount(first.y_test), [8, 8])
    assert len(first.metadata["true_groups_by_level"]) == 4
    assert all(
        np.unique(groups).size == 3
        for groups in first.metadata["true_groups_by_level"]
    )


def test_continuous_scenario_misspecifies_exact_groups():
    data = generate_coefficient_simulation(
        seed=8,
        n_train_per_class=4,
        n_test_per_class=4,
        image_shape=(8, 8),
        scenario="continuous",
    )
    assert all(
        np.unique(groups).size == groups.size
        for groups in data.metadata["true_groups_by_level"]
    )
    assert set(data.X_tests) == {"clean", "high_noise"}


def test_coefficient_generator_operator_matches_executable_representation():
    data = generate_coefficient_simulation(
        seed=18,
        n_train_per_class=5,
        n_test_per_class=4,
        image_shape=(8, 8),
        n_levels=3,
        scenario="grouped",
    )
    transformer = IBSDTransformer(max_levels=3).fit(data.X_train)
    assert transformer.n_levels_ == 3
    expected = data.X_train.reshape(data.X_train.shape[0], -1) @ data.metadata["feature_operator"]
    np.testing.assert_allclose(transformer.transform(data.X_train), expected, atol=1e-10)


def test_hierarchical_coefficient_generator_has_identified_target():
    data = generate_coefficient_simulation(
        seed=21,
        n_train_per_class=5,
        n_test_per_class=4,
        image_shape=(16, 16),
        n_levels=4,
        scenario="grouped",
        basis_strategy="hierarchical",
    )
    operator = np.asarray(data.metadata["feature_operator"])
    assert operator.shape == (256, 60)
    assert np.linalg.matrix_rank(operator, tol=1e-10) == 60
    transformer = IBSDTransformer(
        max_levels=4,
        residual_tolerance=1e-14,
        basis_strategy="hierarchical",
        compute_operator_diagnostics=True,
    ).fit(data.X_train)
    expected = data.X_train.reshape(data.X_train.shape[0], -1) @ operator
    np.testing.assert_allclose(transformer.transform(data.X_train), expected, atol=1e-10)
    assert data.metadata["population_target_identified"] is True


def test_coefficient_generator_targets_population_standardized_coefficients():
    data = generate_coefficient_simulation(
        seed=23,
        n_train_per_class=5,
        n_test_per_class=4,
        image_shape=(16, 16),
        n_levels=4,
        scenario="grouped",
        signal_strength=1.25,
        basis_strategy="hierarchical",
    )
    operator = np.asarray(data.metadata["feature_operator"])
    conditional_covariance = operator.T @ operator
    scales = np.asarray(data.metadata["feature_scales"])
    direction = np.asarray(data.metadata["pixel_discriminant_direction"])

    # The class-conditional IBSD features have common covariance F'F and
    # means +/- mu F'd. Their population raw-feature logistic slope is the
    # LDA slope below; multiplying by feature scales gives the slope on the
    # standardized feature scale used by homogeneity pursuit.
    raw_slope = np.linalg.solve(
        conditional_covariance,
        2.0 * 1.25 * operator.T @ direction,
    )
    standardized_slope = scales * raw_slope
    marginal_covariance = conditional_covariance + np.outer(
        1.25 * operator.T @ direction,
        1.25 * operator.T @ direction,
    )
    np.testing.assert_allclose(
        scales,
        np.sqrt(np.diag(marginal_covariance)),
        rtol=1e-11,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        raw_slope,
        data.metadata["true_original_beta"],
        rtol=1e-9,
        atol=1e-10,
    )
    np.testing.assert_allclose(
        standardized_slope,
        data.metadata["true_standardized_beta"],
        rtol=1e-9,
        atol=1e-10,
    )

    target = np.asarray(data.metadata["true_standardized_beta"])
    start = 0
    for groups in data.metadata["true_groups_by_level"]:
        groups = np.asarray(groups)
        block = target[start : start + groups.size]
        for label in np.unique(groups):
            assert np.ptp(block[groups == label]) < 1e-12
        start += groups.size


def test_identified_logistic_generator_targets_standardized_groups():
    first = generate_identified_logistic_simulation(
        seed=29,
        n_train_per_class=8,
        n_test_per_class=10,
        image_shape=(16, 16),
        scenario="grouped",
    )
    second = generate_identified_logistic_simulation(
        seed=29,
        n_train_per_class=8,
        n_test_per_class=10,
        image_shape=(16, 16),
        scenario="grouped",
    )
    np.testing.assert_array_equal(first.X_train, second.X_train)
    np.testing.assert_array_equal(first.y_train, second.y_train)
    np.testing.assert_array_equal(np.bincount(first.y_train), [8, 8])
    operator = np.asarray(first.metadata["feature_operator"])
    assert np.linalg.matrix_rank(operator, tol=1e-10) == 60
    beta = np.asarray(first.metadata["true_standardized_beta"])
    start = 0
    for groups in first.metadata["true_groups_by_level"]:
        groups = np.asarray(groups)
        block = beta[start : start + groups.size]
        for label in np.unique(groups):
            assert np.ptp(block[groups == label]) < 1e-12
        start += groups.size


def test_shape_conditions_are_paired_but_materially_different():
    data = generate_shape_simulation(
        seed=9, n_train_per_class=5, n_test_per_class=6, image_shape=(12, 12)
    )
    assert all(images.shape[0] == data.y_test.size for images in data.X_tests.values())
    assert set(data.X_tests) == {"clean", "high_noise", "translation", "rotation", "blur"}
    assert not np.array_equal(data.X_tests["clean"], data.X_tests["rotation"])
    assert data.condition_severity["clean"] == 0.0
    assert data.condition_severity["high_noise"] == 1.0


def test_hard_shape_pattern_is_deterministic_and_distinct():
    kwargs = dict(
        seed=19,
        n_train_per_class=5,
        n_test_per_class=6,
        image_shape=(16, 16),
        pattern="tee_ell",
        signal_scale=0.75,
        noise_scale=0.55,
    )
    first = generate_shape_simulation(**kwargs)
    second = generate_shape_simulation(**kwargs)
    assert first.scenario == "tee_ell"
    np.testing.assert_array_equal(first.X_train, second.X_train)
    assert not np.array_equal(first.X_tests["clean"], first.X_tests["translation"])


def test_simulation_parameter_validation():
    with pytest.raises(ValueError, match="scenario"):
        generate_coefficient_simulation(seed=1, scenario="unknown")
    with pytest.raises(ValueError, match="noise_scale"):
        generate_shape_simulation(seed=1, noise_scale=-0.1)
    with pytest.raises(ValueError, match="high_noise_scale"):
        generate_shape_simulation(seed=1, noise_scale=0)


def test_shape_simulation_supports_noiseless_baseline_with_explicit_high_noise():
    data = generate_shape_simulation(
        seed=31,
        n_train_per_class=5,
        n_test_per_class=6,
        image_shape=(16, 16),
        pattern="tee_ell",
        signal_scale=1.0,
        noise_scale=0.0,
        high_noise_scale=1.10,
    )
    assert data.metadata["noise_scale"] == 0.0
    assert data.metadata["high_noise_scale"] == 1.10
    assert np.min(data.X_train) >= 0.0
    assert np.max(data.X_train) <= 1.0
    assert np.min(data.X_tests["clean"]) >= 0.0
    assert np.max(data.X_tests["clean"]) <= 1.0
    assert np.min(data.X_tests["high_noise"]) < 0.0
    assert not np.array_equal(data.X_tests["clean"], data.X_tests["high_noise"])


def test_shape_candidate_conditions_thicken_and_occlude_foreground():
    data = generate_shape_simulation(
        seed=41,
        n_train_per_class=5,
        n_test_per_class=6,
        image_shape=(16, 16),
        pattern="tee_ell",
        signal_scale=1.0,
        noise_scale=0.0,
        high_noise_scale=1.10,
        include_candidate_conditions=True,
        stroke_filter_size=3,
        occlusion_size=4,
    )
    assert {"stroke_width", "partial_occlusion"} <= set(data.X_tests)
    clean_mass = data.X_tests["clean"].sum(axis=(1, 2))
    thick_mass = data.X_tests["stroke_width"].sum(axis=(1, 2))
    occluded_mass = data.X_tests["partial_occlusion"].sum(axis=(1, 2))
    assert np.all(thick_mass > clean_mass)
    assert np.all(occluded_mass < clean_mass)
    repeated = generate_shape_simulation(
        seed=41,
        n_train_per_class=5,
        n_test_per_class=6,
        image_shape=(16, 16),
        pattern="tee_ell",
        signal_scale=1.0,
        noise_scale=0.0,
        high_noise_scale=1.10,
        include_candidate_conditions=True,
        stroke_filter_size=3,
        occlusion_size=4,
    )
    np.testing.assert_array_equal(
        data.X_tests["partial_occlusion"], repeated.X_tests["partial_occlusion"]
    )


def test_shape_partial_occlusion_can_replace_translation():
    data = generate_shape_simulation(
        seed=43,
        n_train_per_class=5,
        n_test_per_class=6,
        image_shape=(16, 16),
        pattern="tee_ell",
        signal_scale=1.0,
        noise_scale=0.0,
        high_noise_scale=1.10,
        replacement_condition="partial_occlusion",
        occlusion_size=6,
    )
    assert set(data.X_tests) == {
        "clean",
        "blur",
        "partial_occlusion",
        "rotation",
        "high_noise",
    }
    assert data.condition_severity["partial_occlusion"] == 0.65
    assert data.metadata["replacement_condition"] == "partial_occlusion"
    assert np.all(
        data.X_tests["partial_occlusion"].sum(axis=(1, 2))
        < data.X_tests["clean"].sum(axis=(1, 2))
    )


def test_shape_simulation_supports_sparse_impulse_corruption():
    data = generate_shape_simulation(
        seed=47,
        n_train_per_class=5,
        n_test_per_class=40,
        image_shape=(16, 16),
        pattern="tee_ell",
        signal_scale=1.0,
        noise_scale=0.0,
        replacement_condition="partial_occlusion",
        occlusion_size=6,
        stress_condition="impulse_corruption",
        impulse_probability=0.10,
    )
    assert set(data.X_tests) == {
        "clean",
        "blur",
        "partial_occlusion",
        "rotation",
        "impulse_corruption",
    }
    changed = data.X_tests["impulse_corruption"] != data.X_tests["clean"]
    # Salt or pepper can equal the original value of a selected binary pixel,
    # so the observed change rate is below the selection probability.
    assert 0.04 < np.mean(changed) < 0.09
    assert data.metadata["impulse_probability"] == 0.10
    assert data.metadata["stress_condition"] == "impulse_corruption"
