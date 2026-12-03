import pickle

import numpy as np
import pytest
from sklearn.base import clone

from ibsdcode import (
    CIBSDClassifier,
    FIBSDClassifier,
)


def toy_images(seed=31, n_samples=24, shape=(8, 8)):
    rng = np.random.default_rng(seed)
    X = rng.normal(scale=0.7, size=(n_samples, *shape))
    y = np.asarray(["low", "high"] * (n_samples // 2))
    X[y == "high", 2:6, 2:6] += 0.7
    return X, y


@pytest.mark.parametrize(
    "estimator",
    [
        CIBSDClassifier(max_levels=3, segmentation_delta=0.02),
        FIBSDClassifier(max_levels=3),
    ],
)
def test_classifier_api_clone_pickle_and_probabilities(estimator):
    X, y = toy_images()
    copied_input = X.copy()
    fitted = clone(estimator).fit(X, y)
    probabilities = fitted.predict_proba(X[:5])
    predictions = fitted.predict(X[:5])
    assert probabilities.shape == (5, 2)
    np.testing.assert_allclose(np.sum(probabilities, axis=1), 1.0)
    assert set(predictions).issubset(set(y))
    np.testing.assert_array_equal(X, copied_input)
    restored = pickle.loads(pickle.dumps(fitted))
    np.testing.assert_allclose(restored.predict_proba(X[:5]), probabilities)


@pytest.mark.parametrize("classifier", [CIBSDClassifier, FIBSDClassifier])
def test_classifier_is_deterministic(classifier):
    X, y = toy_images()
    first = classifier(max_levels=3).fit(X, y)
    second = classifier(max_levels=3).fit(X, y)
    np.testing.assert_array_equal(first.coef_, second.coef_)
    np.testing.assert_array_equal(first.predict(X), second.predict(X))


@pytest.mark.parametrize("classifier", [CIBSDClassifier, FIBSDClassifier])
def test_effective_coefficients_equal_the_shared_staged_pipeline(classifier):
    X, y = toy_images()
    model = classifier(max_levels=3).fit(X, y)
    features = model.transformer_.transform(X)
    standardized = np.zeros_like(features)
    mask = model.retained_feature_mask_
    standardized[:, mask] = (
        features[:, mask] - model.feature_means_[mask]
    ) / model.feature_scales_[mask]
    grouped = np.column_stack(
        [np.sum(standardized[:, group], axis=1) for group in model.groups_]
    )
    active = model.active_group_mask_
    final_design = (
        grouped[:, active] - model.group_means_[active]
    ) / model.group_scales_[active]
    staged = (
        final_design @ model.group_coef_[0] + model.final_group_intercept_[0]
    )
    np.testing.assert_allclose(model.decision_function(X), staged, atol=1e-10)


def test_prediction_does_not_refit_or_leak_test_statistics():
    X, y = toy_images()
    model = FIBSDClassifier(max_levels=3).fit(X[:16], y[:16])
    stored_means = model.feature_means_.copy()
    stored_levels = model.transformer_.n_levels_
    shifted_test = X[16:] + 100.0
    model.predict_proba(shifted_test)
    np.testing.assert_array_equal(model.feature_means_, stored_means)
    assert model.transformer_.n_levels_ == stored_levels
    train_features = model.transformer_.transform(X[:16])
    np.testing.assert_allclose(stored_means, np.mean(train_features, axis=0))


@pytest.mark.parametrize("classifier", [CIBSDClassifier, FIBSDClassifier])
def test_both_methods_handle_all_zero_variance_features(classifier):
    X = np.ones((10, 8, 8))
    y = np.asarray([0, 1] * 5)
    model = classifier(max_levels=2).fit(X, y)
    assert model.n_groups_ == 0
    assert model.n_active_groups_ == 0
    assert model.converged_
    np.testing.assert_allclose(model.predict_proba(X), 0.5)
    np.testing.assert_array_equal(model.predict(X), np.zeros(10, dtype=int))


@pytest.mark.parametrize("classifier", [CIBSDClassifier, FIBSDClassifier])
def test_classifier_rejects_nonbinary_target(classifier):
    X, _ = toy_images(n_samples=6)
    with pytest.raises(ValueError, match="exactly two classes"):
        classifier(max_levels=2).fit(X, [0, 1, 2, 0, 1, 2])


def test_only_detector_changes_when_common_parameters_match():
    X, y = toy_images()
    common = dict(
        max_levels=3,
        initial_ridge_penalty=0.05,
        final_ridge_penalty=0.05,
    )
    c_model = CIBSDClassifier(**common, segmentation_delta=0.01).fit(X, y)
    f_model = FIBSDClassifier(**common, fusion_penalty=0.1).fit(X, y)
    np.testing.assert_array_equal(
        c_model.retained_feature_mask_, f_model.retained_feature_mask_
    )
    np.testing.assert_allclose(c_model.feature_means_, f_model.feature_means_)
    np.testing.assert_allclose(c_model.feature_scales_, f_model.feature_scales_)
    np.testing.assert_allclose(c_model.initial_coef_, f_model.initial_coef_)
    np.testing.assert_allclose(c_model.initial_intercept_, f_model.initial_intercept_)
    assert c_model.diagnostics_["homogeneity_detector"] == "binary_segmentation"
    assert f_model.diagnostics_["homogeneity_detector"] == "fused_denoising"
