import importlib.util

import numpy as np
import pytest
from sklearn.base import clone

from ibsdcode.baselines import (
    RawPixelLogisticClassifier,
    RawPixelRandomForestClassifier,
    RawPixelSVMClassifier,
    RidgeLogisticClassifier,
    UngroupedIBSDClassifier,
)
from ibsdcode.neural import TorchImageClassifier
from ibsdcode.logistic import fit_ridge_logistic
from ibsdcode.simulations import generate_shape_simulation


@pytest.fixture(scope="module")
def small_data():
    return generate_shape_simulation(
        seed=17, n_train_per_class=6, n_test_per_class=6, image_shape=(8, 8)
    )


@pytest.mark.parametrize(
    "estimator",
    [
        RidgeLogisticClassifier(ridge_penalty=0.2),
        RawPixelLogisticClassifier(random_state=1),
        RawPixelRandomForestClassifier(n_estimators=20, random_state=1),
        RawPixelSVMClassifier(C=1.0, random_state=1),
        UngroupedIBSDClassifier(ridge_penalty=0.2, max_levels=2),
    ],
)
def test_classical_comparator_api(estimator, small_data):
    X = small_data.X_train.copy()
    model = clone(estimator).fit(X, small_data.y_train)
    probabilities = model.predict_proba(small_data.X_tests["clean"])
    assert probabilities.shape == (12, 2)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    assert np.isfinite(probabilities).all()
    np.testing.assert_array_equal(X, small_data.X_train)


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="optional PyTorch absent")
@pytest.mark.parametrize("architecture", ["dnn", "cnn"])
def test_neural_comparator_is_deterministic(architecture, small_data):
    kwargs = dict(
        architecture=architecture,
        hidden_units=(12, 6),
        max_epochs=3,
        patience=2,
        random_state=3,
        n_threads=1,
    )
    first = TorchImageClassifier(**kwargs).fit(small_data.X_train, small_data.y_train)
    second = TorchImageClassifier(**kwargs).fit(small_data.X_train, small_data.y_train)
    np.testing.assert_array_equal(
        first.predict_proba(small_data.X_tests["clean"]),
        second.predict_proba(small_data.X_tests["clean"]),
    )
    assert first.best_epoch_ == second.best_epoch_


def test_neural_architecture_validation():
    with pytest.raises(ValueError, match="architecture"):
        TorchImageClassifier(architecture="transformer")._validate_parameters()


def test_ungrouped_ibsd_matches_common_mean_loss_ridge_solver(small_data):
    penalty = 0.2
    model = UngroupedIBSDClassifier(
        ridge_penalty=penalty,
        max_levels=2,
        residual_tolerance=1e-14,
    ).fit(small_data.X_train, small_data.y_train)
    features = model.transformer_.transform(small_data.X_train)
    retained = model.retained_feature_mask_
    standardized = (
        features[:, retained] - model.feature_means_[retained]
    ) / model.feature_scales_[retained]
    target = np.searchsorted(model.classes_, small_data.y_train).astype(float)
    direct = fit_ridge_logistic(
        standardized,
        target,
        ridge_penalty=penalty,
        tolerance=model.newton_tolerance,
        max_iter=model.newton_max_iter,
    )
    np.testing.assert_allclose(
        model.standardized_coef_[0, retained], direct.coef, atol=1e-11
    )
    np.testing.assert_allclose(
        model.standardized_intercept_[0], direct.intercept, atol=1e-11
    )
    np.testing.assert_allclose(
        model.decision_function(small_data.X_train),
        standardized @ direct.coef + direct.intercept,
        atol=1e-10,
    )


def test_ungrouped_ibsd_is_deterministic_and_reports_dimension(small_data):
    estimator = UngroupedIBSDClassifier(
        ridge_penalty=0.05,
        max_levels=2,
        residual_tolerance=1e-14,
    )
    first = clone(estimator).fit(small_data.X_train, small_data.y_train)
    second = clone(estimator).fit(small_data.X_train, small_data.y_train)
    np.testing.assert_array_equal(
        first.predict_proba(small_data.X_tests["clean"]),
        second.predict_proba(small_data.X_tests["clean"]),
    )
    assert first.n_retained_features_ <= first.n_ibsd_features_
    assert first.n_retained_features_ == int(np.sum(first.retained_feature_mask_))


def test_ungrouped_ibsd_raw_variant_matches_direct_ridge_solver(small_data):
    penalty = 0.05
    model = UngroupedIBSDClassifier(
        ridge_penalty=penalty,
        max_levels=2,
        residual_tolerance=1e-14,
        screen_zero_variance=False,
        standardize=False,
    ).fit(small_data.X_train, small_data.y_train)
    features = model.transformer_.transform(small_data.X_train)
    target = np.searchsorted(model.classes_, small_data.y_train).astype(float)
    direct = fit_ridge_logistic(
        features,
        target,
        ridge_penalty=penalty,
        tolerance=model.newton_tolerance,
        max_iter=model.newton_max_iter,
    )
    np.testing.assert_allclose(model.coef_[0], direct.coef, atol=1e-11)
    np.testing.assert_allclose(model.intercept_[0], direct.intercept, atol=1e-11)
    assert model.n_retained_features_ == model.n_ibsd_features_
    assert model.diagnostics_["screen_zero_variance"] is False
    assert model.diagnostics_["standardize"] is False


def test_ridge_logistic_matches_direct_mean_loss_solver(small_data):
    penalty = 0.05
    model = RidgeLogisticClassifier(ridge_penalty=penalty).fit(
        small_data.X_train, small_data.y_train
    )
    flattened = small_data.X_train.reshape(small_data.X_train.shape[0], -1)
    retained = model.retained_pixel_mask_
    standardized = (
        flattened[:, retained] - model.pixel_means_[retained]
    ) / model.pixel_scales_[retained]
    target = np.searchsorted(model.classes_, small_data.y_train).astype(float)
    direct = fit_ridge_logistic(
        standardized,
        target,
        ridge_penalty=penalty,
        tolerance=model.newton_tolerance,
        max_iter=model.newton_max_iter,
    )
    np.testing.assert_allclose(
        model.standardized_coef_[0, retained], direct.coef, atol=1e-11
    )
    np.testing.assert_allclose(
        model.decision_function(small_data.X_train),
        standardized @ direct.coef + direct.intercept,
        atol=1e-10,
    )


def test_svm_default_predictions_follow_direct_decision_rule(small_data):
    model = RawPixelSVMClassifier(C=1.0, random_state=4).fit(
        small_data.X_train, small_data.y_train
    )
    scores = model.decision_function(small_data.X_tests["clean"])
    expected = model.classes_[(scores >= 0.0).astype(int)]
    np.testing.assert_array_equal(model.predict(small_data.X_tests["clean"]), expected)
    probabilities = model.predict_proba(small_data.X_tests["clean"])
    np.testing.assert_allclose(probabilities[:, 1], 1.0 / (1.0 + np.exp(-scores)))
    assert model.probabilities_calibrated_ is False
