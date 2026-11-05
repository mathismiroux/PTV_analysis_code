import numpy as np
import pytest

from scripts.compare_phase_transport import phase_transport, write_comparison


def test_local_products_count_weighting_and_quadrant_closure():
    # Different occupancy at each location: summing weighted phase contributions
    # must close even when the arithmetic phase average does not.
    counts = np.array([[[2, 1], [1, 3], [4, 1], [1, 2]],
                       [[1, 2], [3, 1], [1, 4], [2, 1]]], float)
    rng = np.random.default_rng(84)
    values = rng.normal(size=(3, 2, 4, 2))
    values[1] = -2*values[0]
    sums = values*counts[None]
    weights = np.array([[.25, .75], [1., 0.]])
    draws = np.array([[1, 1], [2, 0], [0, 2]], float)
    got = phase_transport(counts, sums, weights, draws)
    for k, draw in enumerate(draws):
        c = np.einsum('c,cbv->bv', draw, counts)
        s = np.einsum('c,jcbv->jbv', draw, sums)
        mean = s.sum(axis=1)/c.sum(axis=0)
        coherent = s/c[None]-mean[:, None]
        for j in range(2):
            product = coherent[0]*coherent[j+1]/16
            np.testing.assert_allclose(got['coherent'][k, :, :, j], weights @ product.T)
            expected = weights @ ((c/c.sum(axis=0))*product).sum(axis=0)
            np.testing.assert_allclose(got['contribution'][k, :, :, j].sum(axis=1), expected)
    np.testing.assert_allclose(got['quadrants'].sum(axis=2), got['contribution'].sum(axis=2), atol=1e-14)
    assert np.all(got['quadrants'][:, :, [0, 2], 0] == 0)
    shifted = sums+np.array([[100, -20], [-12, 90], [8, -14]])[:, None, None]*counts[None]
    other = phase_transport(counts, shifted, weights, draws)
    for key in got:
        np.testing.assert_allclose(got[key], other[key], atol=1e-13)


def test_spatial_cancellation_does_not_erase_local_transport():
    values = np.array([1, -1, 1, -1], float)[:, None]*np.array([1, -1])[None]
    counts = np.ones((2, 4, 2))
    sums = np.stack([np.tile(values, (2, 1, 1)), -np.tile(values, (2, 1, 1)), np.zeros((2, 4, 2))])
    got = phase_transport(counts, sums, np.array([[.5, .5]]), np.ones((1, 2)))
    np.testing.assert_allclose(got['velocity'], 0)
    np.testing.assert_allclose(got['coherent'][0, 0, :, 0], -1/16)
    assert got['quadrants'][0, 0, 1, 0] == pytest.approx(-1/32)
    assert got['quadrants'][0, 0, 3, 0] == pytest.approx(-1/32)


def test_empty_phase_cannot_silently_change_fixed_support():
    counts = np.ones((2, 4, 2))
    counts[:, 0, 0] = 0
    with pytest.raises(ValueError, match='empty'):
        phase_transport(counts, np.ones((3, 2, 4, 2)), np.array([[.5, .5]]), np.ones((1, 2)))


def test_empty_bootstrap_phase_invalidates_only_affected_region_and_draw():
    counts = np.ones((2, 4, 2))
    counts[0, 0, 0] = 0  # Whole recording is eligible; cycle zero alone is not.
    sums = np.arange(48.).reshape(3, 2, 4, 2)*counts[None]
    weights = np.array([[.5, .5], [0., 1.]])
    draws = np.array([[1, 1], [2, 0], [0, 2]])
    got = phase_transport(counts, sums, weights, draws, allow_empty_draws=True)
    point = phase_transport(counts, sums, weights, draws[:1])
    unaffected = phase_transport(counts[:, :, 1:], sums[:, :, :, 1:],
                                  np.ones((1, 1)), draws)
    for key in got:
        assert np.isnan(got[key][1, 0]).all()
        np.testing.assert_allclose(got[key][:1], point[key])
        np.testing.assert_allclose(got[key][:, 1:], unaffected[key])
        assert np.isfinite(got[key][2, 0]).all()
    expected = np.zeros((2, 3, 2))
    expected[:, 1] = point['contribution'][0].sum(axis=1)
    curves, summaries = [], []
    write_comparison(point, {2: got}, [{'region': 'affected'}, {'region': 'unaffected'}],
                     'SurgeLF', {'frequency_hz': 2.}, expected, 0, curves, summaries)
    affected = next(r for r in summaries if r['region'] == 'affected')
    assert affected['L2_valid_draws'] == 2
    assert affected['L2_requested_draws'] == 3
    assert affected['L2_interval_status'] == 'unavailable_empty_phase_in_bootstrap'
    assert np.isnan(affected['coherent_stress_L2_low95'])
    for row in curves:
        assert np.isfinite(row['coherent_transport'])
        assert np.isnan(row['L2_low95']) == (row['region'] == 'affected')


def test_phase_products_and_conditional_covariances_match_raw_samples(tmp_path):
    import h5py
    from scripts.compare_phase_transport import phase_products
    from scripts.reynolds_stress_robustness import cycle_statistics
    nt, nv, nb = 400, 3, 8
    times = np.arange(nt)/100
    rng = np.random.default_rng(41)
    values = rng.normal(size=(3, nt, nv))
    values += np.array([4., 2., -.5])[:, None, None]
    values[0] += np.cos(4*np.pi*times)[:, None]
    values[1] -= .5*np.cos(4*np.pi*times)[:, None]
    values[2, ::13, 1] = np.nan
    source = tmp_path/'vel.nc'
    with h5py.File(source, 'w') as f:
        f['t'] = times
        for j, key in enumerate('uvw'):
            f[key] = values[j].reshape(nt, 1, 1, nv)
    meta = dict(source=str(source), frequency_hz=2., phase_bins=nb, phase_offset=0., zero_invalid=False, exclude_filled=False)
    stats = cycle_statistics(source, meta, np.arange(nv), tmp_path/'cycles/SurgeLF_1D.h5')
    products, _ = phase_products(tmp_path, tmp_path/'out', 'SurgeLF', 1., meta)
    weights = np.array([[.2, .3, .5]])
    mult = np.array([[1]*8, [2, 0, 1, 1, 0, 2, 1, 1]])
    got = phase_transport(stats[0], stats[1], weights, mult, products)
    units = np.floor(times*2+1e-5).astype(int)
    phase = 4*np.pi*times
    bins = np.minimum(np.floor(np.mod(phase, 2*np.pi)*nb/(2*np.pi)).astype(int), nb-1)
    for r, draw in enumerate(mult):
        indices = np.concatenate([np.tile(np.flatnonzero(units == c), m) for c, m in enumerate(draw)])
        for b in range(nb):
            expected_total = np.zeros(2)
            expected_residual = np.zeros(2)
            for v in range(nv):
                valid = np.isfinite(values[:, indices, v]).all(axis=0)
                all_values = values[:, indices[valid], v]
                ph = values[:, indices[valid & (bins[indices] == b)], v]
                centred = ph-all_values.mean(axis=1)[:, None]
                expected_total += weights[0, v]*(centred[0]*centred[1:]).mean(axis=1)/16
                expected_residual += weights[0, v]*np.cov(ph, bias=True)[0, 1:]/16
            np.testing.assert_allclose(got['total'][r, 0, b], expected_total, atol=1e-13)
            np.testing.assert_allclose(got['residual'][r, 0, b], expected_residual, atol=1e-13)
    np.testing.assert_allclose(got['total'], got['coherent']+got['residual'], atol=1e-13)
