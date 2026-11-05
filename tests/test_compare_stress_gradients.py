import numpy as np

from scripts.compare_stress_gradients import gradient_fields


def fixture():
    z = np.array([-.4, -.3, -.12, -.03, .07, .2, .4])
    y = np.array([-.2, -.12, 0, .08, .21, .4, .6])
    shape = (7, 7, 3)
    uv = np.broadcast_to(2*y[None, :, None]**2, shape)
    uw = np.broadcast_to(3*z[:, None, None]**2, shape)
    mean = np.broadcast_to(.6+y[None, :, None]/4, shape)
    maps = {}
    for part, fraction in [('total', 1.), ('coherent', .3), ('residual', .7)]:
        maps[part+'_uv'], maps[part+'_uw'] = uv*16*fraction, uw*16*fraction
    return maps, mean, (z, y, np.arange(3)), np.ones(shape, bool)


def test_manufactured_nonuniform_gradients_sign_normalization_and_partition():
    maps, mean, coords, support = fixture()
    expected = np.broadcast_to(-4*coords[1][None, :, None]-6*coords[0][:, None, None], mean.shape)
    for step in (1, 2):
        fields, valid = gradient_fields(maps, mean, coords, support, step)
        np.testing.assert_allclose(fields['total_M'][valid], expected[valid], atol=1e-13)
        np.testing.assert_allclose(fields['total_G'][valid], (expected/mean)[valid], atol=1e-13)
        for key in ('My', 'Mz', 'M', 'Gy', 'Gz', 'G'):
            np.testing.assert_allclose(fields['total_'+key][valid],
                                      (fields['coherent_'+key]+fields['residual_'+key])[valid], atol=1e-13)


def test_derivative_cannot_bridge_hole_or_divide_by_nonpositive_mean():
    maps, mean, coords, support = fixture()
    support[3, 3, 1] = False
    fields, valid = gradient_fields(maps, mean, coords, support, 2)
    assert not valid[3, 2, 1]
    assert not valid[2, 3, 1]
    assert not valid[3, 3, 1]
    mean = mean.copy()
    mean[3, 3, 0] = 0
    fields, valid = gradient_fields(maps, mean, coords, support, 1)
    assert not valid[3, 3, 0]
    assert np.isnan(fields['total_G'][3, 3, 0])


def test_static_has_total_gradient_without_invented_phase_partition():
    maps, mean, coords, support = fixture()
    for part in ('coherent', 'residual'):
        for pair in ('uv', 'uw'):
            maps[part+'_'+pair] = np.full(mean.shape, np.nan)
    fields, valid = gradient_fields(maps, mean, coords, support, 1)
    assert valid.any()
    assert np.isfinite(fields['total_G'][valid]).all()
    assert np.isnan(fields['coherent_G']).all()
    assert np.isnan(fields['residual_G']).all()
