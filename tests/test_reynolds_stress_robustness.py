import numpy as np

from scripts.reynolds_stress_robustness import (
    interpolation_matrix, moving_block_counts, resampled_partition, cycle_statistics)
from scripts.common_mask_slab_velocity import align_axis


def test_adjoint_weights_reproduce_interpolated_spatial_average():
    rng = np.random.default_rng(13)
    source = [np.linspace(0, 1, n) for n in (4, 6, 5)]
    target = [np.array([0, .3, .6, 1]), np.array([.2, .45, .8]), np.array([.1, .5, .9])]
    field = rng.normal(size=(4, 6, 5))
    aligned, valid = field, np.ones(field.shape, bool)
    for axis, (src, dst) in enumerate(zip(source, target)):
        aligned, valid = align_axis(aligned, valid, src, dst, axis)
    weights = rng.uniform(size=aligned.size)
    weights /= weights.sum()
    matrix = interpolation_matrix(source, target)
    np.testing.assert_allclose(matrix @ field.ravel(), aligned.ravel(), atol=1e-14)
    np.testing.assert_allclose((matrix.T @ weights) @ field.ravel(), weights @ aligned.ravel())


def test_block_draws_keep_whole_units_and_record_length():
    counts = moving_block_counts(20, 4, 50, 93)
    np.testing.assert_array_equal(counts.sum(axis=1), np.full(50, 20))
    np.testing.assert_array_equal(counts, counts.astype(int))
    np.testing.assert_array_equal(counts, moving_block_counts(20, 4, 50, 93))
    np.testing.assert_array_equal(moving_block_counts(20, 20, 2, 93), np.ones((2, 20)))


def test_cycle_resample_matches_explicit_refit_with_missing_vectors(tmp_path):
    import h5py
    rng = np.random.default_rng(92)
    nt, nv, nb = 400, 4, 8
    times = np.arange(nt)/100
    phase = 4*np.pi*times
    # Spatially distinct means must not enter the local covariance estimates.
    data = rng.normal(size=(3, nt, nv)) + np.arange(nv)[None, None, :]*10
    data[0] += np.cos(phase[:, None])
    data[1] -= np.cos(phase[:, None])
    data[1, ::11, 1] = np.nan
    source = tmp_path/'vel.nc'
    with h5py.File(source, 'w') as f:
        f['t'] = times
        for j, k in enumerate('uvw'):
            f[k] = data[j].reshape(nt, 1, 1, nv)
    meta = dict(frequency_hz=2., phase_bins=nb, phase_offset=0., zero_invalid=False, exclude_filled=False)
    stats = cycle_statistics(source, meta, np.arange(nv), tmp_path/'cycles.h5')
    weights = np.array([[.1, .2, .3, .4], [.5, 0, 0, .5]])
    multiplicities = moving_block_counts(8, 2, 5, 44)
    got = resampled_partition(*stats, multiplicities, weights, True)*16
    units = np.floor(times*2+1e-5).astype(int)
    bins = np.minimum(np.floor(np.mod(phase, 2*np.pi)*nb/(2*np.pi)).astype(int), nb-1)
    for r, mult in enumerate(multiplicities.astype(int)):
        indices = np.concatenate([np.tile(np.flatnonzero(units == c), m) for c, m in enumerate(mult)])
        direct = np.empty((nv, 3, 2))
        for v in range(nv):
            values = data[:, indices, v]
            valid = np.isfinite(values).all(axis=0)
            values = values[:, valid]
            b = bins[indices][valid]
            mean = values.mean(axis=1)
            predicted = np.column_stack([values[:, b == k].mean(axis=1) for k in b])
            total = np.cov(values, bias=True)[0, 1:]
            residual = np.cov(values-predicted, bias=True)[0, 1:]
            direct[v] = [total, total-residual, residual]
        expected = np.einsum('rv,vpq->rpq', weights, direct)
        np.testing.assert_allclose(got[r], expected, atol=1e-12)
    static = resampled_partition(*stats, multiplicities, weights, False)
    assert np.isnan(static[:, :, 1:]).all()
