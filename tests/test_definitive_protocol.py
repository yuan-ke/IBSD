import numpy as np

from ibsdcode.definitive_protocol import (
    MODELS12_METHODS,
    replication_seeds,
)


def test_definitive_replication_seeds_are_reproducible_and_distinct():
    first = replication_seeds(5)
    second = replication_seeds(5)
    assert first == second
    assert len(set(first)) == 5
    assert all(isinstance(value, int) for value in first)


def test_definitive_models12_method_set_is_locked():
    assert MODELS12_METHODS == (
        "C-IBSD",
        "F-IBSD",
        "Naive IBSD",
        "Ridge Logistic",
        "SVM",
        "RF",
        "DNN",
        "CNN",
    )
