import numpy as np
import pytest

from scripts.plot_case_energy import compare_station, discover
from ptv_flow.forcing_response import ENERGY_FIELDS


def fixture_maps(static=False):
    coords = [np.array([0., 1.]), np.array([0., 1.]), np.linspace(0, .5, 11)]
    shape = (2, 2, 11)
    maps = {key: np.full(shape, np.nan) for key in ENERGY_FIELDS}
    maps.update(total_energy=np.full(shape, 4.), support=np.ones(shape, dtype=bool),
                valid_fraction=np.ones(shape))
    if not static:
        maps.update(forcing_energy=np.full(shape, .5), phase_locked_energy=np.ones(shape),
                    residual_energy=np.full(shape, 3.))
    meta = dict(rotor_diameter=1., rotor_y=0., rotor_z=0., min_valid_fraction=.9,
                phase_bins=32, min_phase_samples=3, exclude_filled=False,
                zero_invalid=False, slab_width_D=.1, slab_origin_D=0.,
                frequency_hz=None if static else 2.)
    return coords, maps, meta


def test_common_support_excludes_outlier_and_preserves_partition():
    static, moving = fixture_maps(True), fixture_maps()
    static[1]['total_energy'][0, 0, :] = 999.
    moving[1]['support'][0, 0, :] = False
    rows, audit = compare_station(1., {'Static': static, 'SurgeLF': moving},
                                  {'y': (0., 1.), 'z': (0., 1.)}, 1)
    assert audit['retained_slab_centres_D'] == pytest.approx([.15, .25, .35])
    assert len(rows) == 6
    for row in rows:
        assert row['total_energy'] == pytest.approx(4.)
        assert row['coverage_fraction'] == pytest.approx(.75)
        if row['case'] == 'Static':
            assert np.isnan(row['phase_locked_energy'])
        else:
            assert row['phase_locked_fraction'] == pytest.approx(.25)
            assert row['energy_closure_error'] == pytest.approx(0.)


def test_missing_analysis_or_incompatible_settings_rejected(tmp_path):
    path = tmp_path / 'Static_1D/pod_energy_valid90/forcing_response/energy_maps.h5'
    path.parent.mkdir(parents=True)
    path.touch()
    with pytest.raises(ValueError, match='Missing cases'):
        discover(tmp_path, 'pod_energy_valid90', ['Static', 'SurgeLF'], [1.625])
    static, moving = fixture_maps(True), fixture_maps()
    moving[2]['min_valid_fraction'] = .8
    with pytest.raises(ValueError, match='Incompatible'):
        compare_station(1., {'Static': static, 'SurgeLF': moving},
                        {'y': (0., 1.), 'z': (0., 1.)}, 1)


def test_station_exclusion_and_exact_run_selection(tmp_path):
    for station, run in [(1., 'pod_energy_valid90'), (1.625, 'pod_energy_valid90'),
                         (2.25, 'pod_energy_valid90_trial')]:
        path = tmp_path / f'Static_{station:g}D/{run}/forcing_response/energy_maps.h5'
        path.parent.mkdir(parents=True)
        path.touch()
    groups = discover(tmp_path, 'pod_energy_valid90', ['Static'], [1.625])
    assert list(groups) == [1.]


def test_interpolation_requires_both_contributing_voxels():
    static, moving = fixture_maps(True), fixture_maps()
    moving[0][0] = np.array([-.5, 1.5])
    moving[1]['support'][0, :, :] = False
    with pytest.raises(ValueError, match='No shared valid support'):
        compare_station(1., {'Static': static, 'SurgeLF': moving},
                        {'y': (0., 1.), 'z': (0., 1.)}, 1)
