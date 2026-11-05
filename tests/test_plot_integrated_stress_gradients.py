import numpy as np
import pytest

from scripts.plot_integrated_stress_gradients import integrate


def test_partial_integral_does_not_impute_or_renormalize_missing_interval():
    values = np.array([2., 2., np.nan, 2.])
    mask = np.array([True, True, False, True])
    widths = np.array([.05, .15, .2, .1])
    observed, interval, supported, coverage = integrate(values, mask, widths, .5)
    assert observed == pytest.approx(.6)
    assert interval == pytest.approx(1.2)
    assert supported == pytest.approx(2.)
    assert coverage == pytest.approx(.6)


def test_unexpected_nonfinite_value_does_not_shrink_common_support():
    result = integrate(np.array([1., np.nan]), np.ones(2, bool), np.array([.25,.25]), .5)
    assert np.isnan(result[:3]).all()
    assert result[3] == 1.


def test_axial_average_and_covariance_partition_preserve_integrals():
    weights = np.array([.1,.2,.2])[:,None]*np.array([.025,.075])[None]
    coherent = np.arange(6.).reshape(3,2)
    residual = coherent**2
    mask = np.ones((3,2), bool)
    total = integrate(coherent+residual, mask, weights, .05)
    first = integrate(coherent, mask, weights, .05)
    second = integrate(residual, mask, weights, .05)
    np.testing.assert_allclose(total[:3], np.array(first[:3])+np.array(second[:3]))
    assert total[3] == pytest.approx(1.)
