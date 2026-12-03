import numpy as np
import pytest

from ibsdcode import CIBSDClassifier, FIBSDClassifier


def separated_images():
    template = np.zeros((8, 8))
    template[1:7, 2:6] = 1.0
    amplitudes = np.linspace(0.8, 1.2, 10)
    negative = -amplitudes[:, None, None] * template
    positive = amplitudes[:, None, None] * template
    return np.concatenate((negative, positive)), np.asarray([0] * 10 + [1] * 10)


@pytest.mark.parametrize("classifier", [CIBSDClassifier, FIBSDClassifier])
def test_both_ibsd_estimators_remain_finite_under_separation(classifier):
    X, y = separated_images()
    model = classifier(max_levels=3).fit(X, y)
    assert model.converged_
    assert not model.separation_detected_
    assert not model.used_finite_iterate_fallback_
    assert np.isfinite(model.coef_).all()
    probabilities = model.predict_proba(X)
    assert np.isfinite(probabilities).all()
    assert np.all((probabilities > 0.0) & (probabilities < 1.0))
