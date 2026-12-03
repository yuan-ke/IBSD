import numpy as np
import pytest

from ibsdcode.metrics import binary_metrics, perturbation_summary, robustness_summary


def test_binary_metrics_are_exact_for_perfect_predictions():
    metrics = binary_metrics([0, 0, 1, 1], [0.0, 0.1, 0.9, 1.0])
    assert metrics["balanced_accuracy"] == 1.0
    assert metrics["roc_auc"] == 1.0
    assert metrics["brier_score"] == pytest.approx(0.005)


def test_robustness_summary_orders_by_severity():
    summary = robustness_summary(
        {"hard": 0.5, "clean": 0.9, "medium": 0.7},
        {"clean": 0.0, "medium": 0.5, "hard": 1.0},
    )
    assert summary["worst_balanced_accuracy"] == 0.5
    assert summary["robustness_auc"] == pytest.approx(0.7)


def test_perturbation_summary_does_not_order_distinct_perturbations():
    summary = perturbation_summary(
        {"clean": 0.95, "blur": 0.85, "occlusion": 0.70, "impulse": 0.80}
    )
    assert summary["clean_balanced_accuracy"] == 0.95
    assert summary["mean_perturbed_balanced_accuracy"] == pytest.approx(0.7833333333)
    assert summary["worst_perturbed_balanced_accuracy"] == 0.70
    assert summary["clean_to_mean_drop"] == pytest.approx(0.1666666667)
    assert summary["clean_to_worst_drop"] == pytest.approx(0.25)


def test_metrics_reject_invalid_probabilities():
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        binary_metrics([0, 1], [-0.1, 0.8])
