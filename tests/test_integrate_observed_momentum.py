import numpy as np
import pytest
from scripts.integrate_observed_momentum import collapse_slab, integrate_fields, common_footprint


def test_integrate_local_nonlinear_quantity_before_axial_average():
    u = np.broadcast_to(np.array([.2, .8]), (3, 3, 2)).copy()
    fields, mask = collapse_slab(u, np.ones_like(u, bool), np.array([.05, .05]))
    result = integrate_fields(fields, mask, [np.array([0., .5, 1.])]*2, {'y': (0, 1), 'z': (0, 1)})
    assert result['area_D2'] == pytest.approx(1)
    assert result['momentum_deficit_integral'] == pytest.approx(.16)
    assert result['momentum_deficit_integral'] != pytest.approx(.5*(1-.5))
    assert result['velocity_deficit_integral'] == pytest.approx(.5)
    assert result['mean_momentum_flux_integral'] == pytest.approx(.34)


def test_missing_slice_removes_whole_column_and_no_coverage_correction():
    u = np.full((3, 3, 2), .4)
    valid = np.ones_like(u, bool)
    valid[1, 1, 0] = False
    fields, mask = collapse_slab(u, valid, np.array([.05, .05]))
    assert not mask[1, 1]
    result = integrate_fields(fields, mask, [np.array([0., .5, 1.])]*2, {'y': (0, 1), 'z': (0, 1)})
    assert result['area_D2'] == pytest.approx(.75)
    assert result['momentum_deficit_integral'] == pytest.approx(.75*.24)
    empty = integrate_fields(fields, np.zeros_like(mask), [np.array([0., .5, 1.])]*2, {'y': (0, 1), 'z': (0, 1)})
    assert np.isnan(empty['momentum_deficit_integral'])


def test_common_footprint_requires_all_interpolation_contributors():
    first = dict(coords=[np.array([0., .5, 1.])]*2, footprint=np.ones((3, 3), bool), fields={'a': {'U': np.ones((3, 3))}})
    second = dict(coords=[np.array([0., .25, .75, 1.])]*2, footprint=np.ones((4, 4), bool), fields={'a': {'U': np.ones((4, 4))}})
    second['footprint'][1, 1] = False
    _, fields, mask = common_footprint({1: first, 2: second})
    assert not mask[1, 1]
    assert mask[-1, -1]
