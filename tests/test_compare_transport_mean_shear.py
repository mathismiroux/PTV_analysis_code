import numpy as np

from scripts.compare_transport_mean_shear import centred_gradient, shear_fields, spatial_mean, observed_shear_peaks


def test_nonuniform_quadratic_derivative_for_both_stencils():
    z = np.array([-.4, -.3, -.12, -.03, .07, .2, .4])
    y = np.array([-.2, -.12, 0, .08, .21, .4, .6])
    u = (2*y[None, :, None]**2+3*z[:, None, None]**2+np.zeros((7, 7, 3)))
    valid = np.ones_like(u, bool)
    for step in (1, 2):
        dy, sy = centred_gradient(u, y, 1, step, valid)
        dz, sz = centred_gradient(u, z, 0, step, valid)
        np.testing.assert_allclose(dy[sy], np.broadcast_to(4*y[None, :, None], u.shape)[sy], atol=1e-13)
        np.testing.assert_allclose(dz[sz], np.broadcast_to(6*z[:, None, None], u.shape)[sz], atol=1e-13)
        assert np.isnan(dy[:, :step]).all()
        assert np.isnan(dz[-step:]).all()


def test_wide_stencil_does_not_jump_a_missing_intermediate_voxel():
    x = np.arange(9, dtype=float)
    values = x[:, None]**2
    valid = np.ones_like(values, bool)
    valid[3] = False
    derivative, support = centred_gradient(values, x, 0, 2, valid)
    assert not support[4, 0]  # endpoints 2 and 6 exist, but intervening 3 does not
    assert np.isnan(derivative[4, 0])
    assert support[6, 0]


def test_local_flux_shear_products_sign_and_partition():
    # Mean shear reverses across space, so a positive spatially averaged stress
    # cannot classify down/counter-gradient transport on its own.
    dy, dz = np.array([-2., 1.]), np.array([1., -3.])
    fields = {}
    for part, uv, uw in [('coherent', [2., -1.], [-1., 2.]),
                         ('residual', [-1., -1.], [1., 1.]),
                         ('total', [1., -2.], [0., 3.])]:
        fields[part+'_uv'], fields[part+'_uw'] = np.array(uv)*16, np.array(uw)*16
    got = shear_fields(np.array([.5, .8]), fields, dy, dz)
    np.testing.assert_allclose(got['coherent_P'], [5., 7.])
    np.testing.assert_allclose(got['total_P'], got['coherent_P']+got['residual_P'])
    weights = np.ones(2)
    assert spatial_mean(got['coherent_Py'], weights, np.ones(2, bool)) == 2.5
    assert -np.mean(fields['coherent_uv']/16)*np.mean(dy) != 2.5


def test_shear_maximum_at_support_edge_is_not_reported_as_an_interior_peak():
    rows = []
    for case, gradient in [('SurgeLF', [1, 2, 3, 4, 5]), ('PitchLF', [1, 2, 5, 3, 1])]:
        for y, g in zip(np.arange(5)*.1, gradient):
            rows.append(dict(station_D=2.25, mask='pair', case=case, stencil_step=1,
                             y_D=y, dUdy=g, coverage_fraction=1.))
    peaks = observed_shear_peaks(rows)
    assert peaks[0]['status'] == 'maximum_at_supported_profile_edge'
    assert peaks[1]['status'] == 'observed_interior_maximum'
