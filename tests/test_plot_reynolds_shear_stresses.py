import numpy as np
import pytest
import h5py

from scripts.plot_reynolds_shear_stresses import PAIRS, covariance_partition, native_statistics
from ptv_flow.forcing_response import run_forcing_response


def statistics(values, bins, valid, nb):
    counts = np.array([np.sum(valid & (bins == b)) for b in range(nb)], float)[:, None]
    sums = np.array([values[:, valid & (bins == b)].sum(axis=1) for b in range(nb)]).T[:, :, None]
    products = np.array([np.sum(values[i, valid]*values[j, valid]) for i, j in PAIRS])[:, None]
    return counts, sums, products


def test_uneven_sampling_missing_vectors_and_negative_shear():
    # Nonuniform phase occupancy; missing samples must not be treated as zero.
    bins = np.array([0, 0, 0, 0, 1, 1, 2, 2, 2])
    values = np.array([[3, 5, 8, 99, 1, 2, 4, 7, 2],
                       [1, -2, -3, 99, 8, 6, 3, 1, 5],
                       [0, 1, 2, 99, 0, 1, 4, 2, 1]], float)
    valid = np.arange(9) != 3
    total, coherent, residual = covariance_partition(*statistics(values, bins, valid, 3))
    observed = values[:, valid]
    centred = observed-observed.mean(axis=1, keepdims=True)
    predicted = np.column_stack([values[:, valid & (bins == b)].mean(axis=1) for b in bins[valid]])
    error = observed-predicted
    expected_total = centred@centred.T/observed.shape[1]
    expected_residual = error@error.T/observed.shape[1]
    for k, (i, j) in enumerate(PAIRS):
        assert total[k, 0] == pytest.approx(expected_total[i, j])
        assert residual[k, 0] == pytest.approx(expected_residual[i, j])
    assert total[1, 0] < 0
    np.testing.assert_allclose(total, coherent+residual, atol=1e-12)
    shifted = values+np.array([1000., -70., 20.])[:, None]
    for first, second in zip((total, coherent, residual), covariance_partition(*statistics(shifted, bins, valid, 3))):
        np.testing.assert_allclose(first, second, atol=2e-10)


def test_quadrature_has_energy_but_no_coherent_uv_transport():
    phase = np.tile(2*np.pi*(np.arange(32)+.5)/32, 8)
    bins = np.tile(np.arange(32), 8)
    alternating = np.repeat((-1.)**np.arange(8), 32)
    values = np.array([4+np.cos(phase)+.2*alternating,
                       2*np.sin(phase)-.3*alternating,
                       np.cos(phase)])
    total, coherent, residual = covariance_partition(*statistics(values, bins, np.ones(256, bool), 32))
    assert coherent[1, 0] == pytest.approx(0, abs=1e-12)
    assert coherent[0, 0] == pytest.approx(.5)
    assert coherent[3, 0] == pytest.approx(2)
    assert residual[1, 0] == pytest.approx(-.06)
    assert coherent[2, 0] == pytest.approx(.5)
    np.testing.assert_allclose(total, coherent+residual, atol=1e-12)


def test_static_has_no_invented_phase_decomposition():
    values = np.array([[1, 2, 3], [3, 2, 1], [0, 1, 0]], float)
    total, coherent, residual = covariance_partition(*statistics(values, np.zeros(3), np.ones(3, bool), 1), periodic=False)
    assert total[1, 0] == pytest.approx(-2/3)
    assert np.isnan(coherent).all()
    assert np.isnan(residual).all()


def test_streaming_matches_reference_energy_and_cache_provenance(tmp_path):
    folder = tmp_path/'SurgeLF_1D'
    folder.mkdir()
    source = folder/'interpolated_velocity.nc'
    times = (np.arange(256)+.5)/64
    cycles = np.floor(2*times).astype(int)
    phase = 4*np.pi*times
    values = [4+np.cos(phase)+.4*(-1.)**cycles,
              .5*np.sin(phase)-.2*(-1.)**cycles, np.zeros(len(times))]
    with h5py.File(source, 'w') as f:
        f['t'] = times
        f['x'] = [0., .1, .2, .3]
        f['y'] = [-1., 0., 1.]
        f['z'] = [-1., 0., 1.]
        for key, v in zip('uvw', values):
            f.create_dataset(key, data=np.broadcast_to(v[:, None, None, None], (256, 3, 3, 4)),
                             chunks=(32, 3, 3, 4))
    reference = folder/'reference'
    run_forcing_response(source, reference, rotor_diameter=1., spatial_chunk=10)
    cache = folder/'covariance.h5'
    _, maps, _ = native_statistics(source, reference/'energy_maps.h5', cache)
    np.testing.assert_allclose(maps['coherent_uv'], 0, atol=1e-12)
    np.testing.assert_allclose(maps['total_uv'], -.08, atol=1e-12)
    np.testing.assert_allclose(maps['residual_uv'], -.08, atol=1e-12)
    _, cached, _ = native_statistics(source, reference/'energy_maps.h5', cache)
    np.testing.assert_array_equal(cached['total_uv'], maps['total_uv'])
    with h5py.File(source, 'a') as f:
        f.attrs['changed'] = 'changed'
    with pytest.raises(ValueError, match='Stale cache'):
        native_statistics(source, reference/'energy_maps.h5', cache)
