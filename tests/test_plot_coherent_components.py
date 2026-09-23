import numpy as np
import h5py

from ptv_flow.forcing_response import voxel_budget
from scripts.plot_coherent_components import calculate_components, component_energies


def test_component_shares_known_signal_and_reference_closure():
    times = (np.arange(256) + .5) / 64
    phase = 2 * np.pi * 2 * times
    cycles = np.floor(2 * times).astype(int)
    data = np.stack([3 + np.cos(phase) + .4 * (-1.)**cycles,
                     1 + .5 * np.sin(phase), np.zeros(len(times))])[:, :, None]
    valid = np.ones((len(times), 1), dtype=bool)
    meta = dict(frequency_hz=2., phase_offset=0., phase_bins=32)
    coherent, total = component_energies(data, valid, times, meta)
    np.testing.assert_allclose(coherent[:, 0], [.25, .0625, 0.], atol=1e-12)
    np.testing.assert_allclose(total[:, 0], [.33, .0625, 0.], atol=1e-12)
    reference = voxel_budget(data, valid, times, 2.)
    np.testing.assert_allclose(coherent.sum(axis=0), reference['phase_locked_energy'])
    shares = coherent / total.sum(axis=0)
    np.testing.assert_allclose(shares.sum(axis=0), reference['phase_locked_energy']/reference['total_energy'])


def test_gaps_and_phase_offset_match_reference_estimator():
    rng = np.random.default_rng(27)
    times = np.arange(300) / 60
    data = rng.normal(size=(3, len(times), 4))
    valid = rng.random((len(times), 4)) > .1
    data[:, ~valid] = np.nan
    meta = dict(frequency_hz=2., phase_offset=.7, phase_bins=12)
    coherent, total = component_energies(data, valid, times, meta)
    reference = voxel_budget(data, valid, times, 2., phase_bins=12, phase_offset=.7)
    np.testing.assert_allclose(coherent.sum(axis=0), reference['phase_locked_energy'], atol=1e-12)
    np.testing.assert_allclose(total.sum(axis=0), reference['total_energy'], atol=1e-12)


def test_streamed_file_matches_reference_with_missing_vectors(tmp_path):
    rng = np.random.default_rng(4)
    times = (np.arange(256) + .5) / 64
    data = rng.normal(size=(3, len(times), 12)) + np.array([4., 1., -1.])[:, None, None]
    data[:, 0, 0] = np.nan
    data[1, 12, 3] = -999.
    valid = np.all(np.isfinite(data), axis=0) & np.all(data != -999., axis=0)
    meta = dict(frequency_hz=2., phase_offset=0., phase_bins=32, rotor_diameter=1.,
                rotor_y=0., rotor_z=0., snapshots=len(times), zero_invalid=False,
                exclude_filled=False)
    ref = voxel_budget(data, valid, times, 2.)
    coords = [np.arange(n, dtype=float) for n in (2, 2, 3)]
    source = tmp_path / 'interpolated_velocity.nc'
    with h5py.File(source, 'w') as f:
        f['t'] = times
        for axis, coord in zip('zyx', coords):
            f[axis] = coord
        for ic, component in enumerate('uvw'):
            dataset = f.create_dataset(component, data=data[ic].reshape(len(times), 2, 2, 3),
                                       chunks=(37, 1, 2, 3))
            dataset.attrs['missing_value'] = -999.
    maps = {key: ref[key].reshape(2, 2, 3) for key in ('phase_locked_energy', 'total_energy')}
    maps['support'] = np.ones((2, 2, 3), dtype=bool)
    result = calculate_components(source, (coords, maps, meta))
    expected, _ = component_energies(data, valid, times, meta)
    np.testing.assert_allclose(result.reshape(3, -1), expected, rtol=1e-12, atol=1e-12)
