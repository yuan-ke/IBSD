import numpy as np

from ibsdcode.logistic import (
    fit_ridge_logistic,
    fit_unpenalized_logistic_no_intercept,
    logistic_loss_gradient_hessian,
)


def test_logistic_gradient_and_hessian_match_finite_differences():
    rng = np.random.default_rng(12)
    X = rng.normal(size=(9, 4))
    y = rng.integers(0, 2, size=9)
    parameters = rng.normal(size=5)
    penalty = 0.17
    loss, gradient, hessian = logistic_loss_gradient_hessian(
        X,
        y,
        parameters[1:],
        intercept=parameters[0],
        ridge_penalty=penalty,
    )
    assert np.isfinite(loss)
    epsilon = 1e-5
    numerical_gradient = np.empty_like(parameters)
    numerical_hessian = np.empty_like(hessian)
    for index in range(parameters.size):
        direction = np.zeros_like(parameters)
        direction[index] = epsilon
        plus = logistic_loss_gradient_hessian(
            X,
            y,
            (parameters + direction)[1:],
            intercept=(parameters + direction)[0],
            ridge_penalty=penalty,
        )
        minus = logistic_loss_gradient_hessian(
            X,
            y,
            (parameters - direction)[1:],
            intercept=(parameters - direction)[0],
            ridge_penalty=penalty,
        )
        numerical_gradient[index] = (plus[0] - minus[0]) / (2 * epsilon)
        numerical_hessian[:, index] = (plus[1] - minus[1]) / (2 * epsilon)
    np.testing.assert_allclose(gradient, numerical_gradient, rtol=2e-6, atol=2e-7)
    np.testing.assert_allclose(hessian, numerical_hessian, rtol=2e-5, atol=2e-6)


def test_ridge_logistic_is_finite_on_completely_separated_data():
    X = np.arange(-8.0, 9.0).reshape(-1, 1)
    y = (X[:, 0] > 0).astype(float)
    fit = fit_ridge_logistic(X, y, ridge_penalty=0.1)
    assert fit.converged
    assert np.isfinite(fit.coef).all()
    assert np.isfinite(fit.intercept)
    assert fit.gradient_norm < 1e-7


def test_strict_irls_flags_separation_and_keeps_finite_iterate():
    X = np.r_[np.arange(-8.0, 0.0), np.arange(1.0, 9.0)].reshape(-1, 1)
    y = (X[:, 0] > 0).astype(float)
    fit = fit_unpenalized_logistic_no_intercept(X, y, max_iter=30)
    assert fit.separation_detected
    assert fit.used_finite_iterate_fallback
    assert not fit.converged
    assert np.isfinite(fit.coef).all()


def test_unpenalized_irls_converges_without_separation():
    X = np.asarray([[-2.0], [-1.0], [-0.5], [0.5], [1.0], [2.0]])
    y = np.asarray([0.0, 1.0, 0.0, 1.0, 0.0, 1.0])
    fit = fit_unpenalized_logistic_no_intercept(X, y)
    assert fit.converged
    assert not fit.separation_detected
    assert not fit.used_finite_iterate_fallback
