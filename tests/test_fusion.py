import numpy as np

from ibsdcode.fusion import fused_denoise, fused_groups


def _sets(groups):
    return {frozenset(group.tolist()) for group in groups}


def test_zero_fusion_penalty_is_identity():
    values = np.asarray([3.0, -1.0, 2.0])
    fit = fused_denoise(values, penalty=0.0)
    np.testing.assert_array_equal(fit.values, values)
    assert fit.converged


def test_large_fusion_penalty_gives_common_mean_and_one_group():
    values = np.asarray([4.0, -1.0, 2.0, 7.0])
    groups, fit = fused_groups(values, penalty=100.0, tolerance=1e-9)
    assert fit.converged
    np.testing.assert_allclose(fit.values, np.mean(values), atol=1e-6)
    assert _sets(groups) == {frozenset(range(4))}


def test_fusion_recovers_well_separated_sorted_blocks():
    groups, fit = fused_groups(
        [5.1, 0.0, 5.0, 0.1], penalty=0.2, group_tolerance=1e-4
    )
    assert fit.converged
    assert _sets(groups) == {frozenset((0, 2)), frozenset((1, 3))}


def test_fusion_is_deterministic():
    kwargs = dict(penalty=0.5, rho=1.3, tolerance=1e-8)
    first = fused_denoise([0.0, 1.0, -1.0, 3.0], **kwargs)
    second = fused_denoise([0.0, 1.0, -1.0, 3.0], **kwargs)
    np.testing.assert_array_equal(first.values, second.values)
