import json

import h5py
import numpy as np
import pytest

from ptv_flow.forcing_response import run_forcing_response
from scripts.plot_reynolds_shear_stresses import native_statistics
from scripts.rerun_transport_valid50 import THRESHOLD, ensure_reference, reference_settings


def test_expanded_stress_support_excludes_exactly_half_and_checks_cache(tmp_path):
    folder = tmp_path/'SurgeLF_1D'
    folder.mkdir()
    source = folder/'interpolated_velocity.nc'
    times = (np.arange(256)+.5)/64
    wave = np.cos(4*np.pi*times)
    with h5py.File(source, 'w') as f:
        f['t'], f['z'], f['y'], f['x'] = times, [-.1, 0, .1], [0, .1, .2], [0, .1, .2, .3]
        for key, series in zip('uvw', (4+wave, -wave, .2*wave)):
            values = np.broadcast_to(series[:, None, None, None], (256, 3, 3, 4)).copy()
            # Missing v alone invalidates the whole velocity vector.
            if key == 'v':
                for ix, count in enumerate((129, 128, 127)):
                    values[count:, :, :, ix] = np.nan
            f[key] = values
    previous = folder/'previous'
    run_forcing_response(source, previous, rotor_diameter=1.)
    with h5py.File(previous/'energy_maps.h5') as f:
        meta = json.loads(f.attrs['metadata_json'])
        old_support = f['support'][:].astype(bool)
    item = dict(source=source, reference=tmp_path/'expanded', meta=meta, label='SurgeLF_1D')
    ensure_reference(item)
    reference = item['reference']/'energy_maps.h5'
    with h5py.File(reference) as f:
        support = f['support'][:].astype(bool)
        assert support[:, :, 0].all()  # 129/256: newly eligible.
        assert not support[:, :, 1:3].any()  # Exactly 50% and below excluded.
        assert support[:, :, 3].all()
        assert not np.any(old_support & ~support)
        assert THRESHOLD > .5
        assert json.loads(f.attrs['metadata_json'])['min_valid_fraction'] == THRESHOLD
    _, maps, _ = native_statistics(source, reference, tmp_path/'expanded_stress.h5')
    centred = wave[:129]-wave[:129].mean()
    np.testing.assert_allclose(maps['total_uv'][:, :, 0], -np.mean(centred**2), atol=1e-12)
    np.testing.assert_allclose(maps['total_uv'][support],
                               (maps['coherent_uv']+maps['residual_uv'])[support], atol=1e-12)
    ensure_reference(item)  # Same source/settings are safely reusable.
    with h5py.File(source, 'a') as f:
        f.attrs['modified'] = True
    with pytest.raises(ValueError, match='stale reference'):
        ensure_reference(item)


def test_reference_settings_preserve_missing_sample_policy_and_phase_checks():
    meta = dict(frequency_hz=2., phase_bins=32, phase_offset=.1, min_phase_samples=3,
                rotor_diameter=1200., rotor_y=1., rotor_z=2., y_bounds_D=[0., .7],
                z_bounds_D=[-.25, .25], slab_width_D=.1, slab_origin_D=0.,
                exclude_filled=True, zero_invalid=True)
    settings = reference_settings(meta)
    assert settings['min_valid_fraction'] == THRESHOLD
    assert settings['min_phase_samples'] == 3
    assert settings['exclude_filled'] and settings['zero_invalid']
    assert settings['phase_offset'] == .1
    assert settings['y_bounds_d'] == meta['y_bounds_D']
