import numpy as np
import pytest

from ibsdcode import (
    CIBSDClassifier,
    FIBSDClassifier,
)
from ibsdcode.explain import explain_multilevel, level_ablated_scores


@pytest.mark.parametrize(
    "estimator",
    [
        CIBSDClassifier(max_levels=4, segmentation_delta=0.05),
        FIBSDClassifier(max_levels=4, fusion_penalty=0.1),
    ],
)
def test_multilevel_explanation_is_complete(estimator):
    rng = np.random.default_rng(3)
    X = rng.normal(size=(24, 12, 12))
    X[1::2, 3:9, 4:8] += 1.5
    y = np.arange(24) % 2
    estimator.fit(X, y)
    explanation = explain_multilevel(estimator, X[:5])
    assert explanation.level_contributions.shape == (5, 4)
    assert explanation.level_reconstructions.shape == (5, 4, 12, 12)
    assert explanation.evidence_maps.shape == (5, 4, 12, 12)
    np.testing.assert_allclose(
        explanation.decision_scores, estimator.decision_function(X[:5]), atol=1e-10
    )
    np.testing.assert_allclose(
        explanation.level_reconstructions.sum(axis=1),
        estimator.transformer_.reconstruct(X[:5]),
        atol=1e-10,
    )
    np.testing.assert_allclose(
        explanation.evidence_maps.sum(axis=(2, 3)),
        explanation.level_contributions,
        atol=1e-10,
    )
    expected_ablated = (
        estimator.decision_function(X[:5])[:, None]
        - explanation.level_contributions
    )
    np.testing.assert_allclose(level_ablated_scores(explanation), expected_ablated)
