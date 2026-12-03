import numpy as np

from ibsdcode.segmentation import binary_segmentation_groups


def _sets(groups):
    return {frozenset(group.tolist()) for group in groups}


def test_high_threshold_returns_one_group():
    groups = binary_segmentation_groups([4.0, -2.0, 1.0, 9.0], threshold=np.inf)
    assert _sets(groups) == {frozenset(range(4))}


def test_binary_segmentation_recovers_two_coefficient_blocks():
    groups = binary_segmentation_groups([5.1, 0.0, 5.0, 0.1], threshold=0.01)
    assert _sets(groups) == {frozenset((0, 2)), frozenset((1, 3))}


def test_zero_threshold_splits_distinct_values_but_keeps_ties():
    groups = binary_segmentation_groups([2.0, 1.0, 2.0, 1.0], threshold=0.0)
    assert _sets(groups) == {frozenset((0, 2)), frozenset((1, 3))}


def test_segmentation_is_deterministic_under_ties():
    first = binary_segmentation_groups([0.0, 0.0, 1.0, 1.0], threshold=0.01)
    second = binary_segmentation_groups([0.0, 0.0, 1.0, 1.0], threshold=0.01)
    assert all(np.array_equal(a, b) for a, b in zip(first, second, strict=True))
