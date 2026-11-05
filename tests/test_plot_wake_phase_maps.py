import numpy as np
import h5py
from types import SimpleNamespace

from scripts.plot_wake_phase_maps import phase_interpolate, load_plane, radial_reduce


def test_periodic_interpolation_across_zero_and_quarter_cycle():
    phase = np.radians([45, 135, 225, 315])
    values = np.array([2., 4., -4., -2.])[:, None, None]
    np.testing.assert_allclose(phase_interpolate(phase, values, 0), 0)
    np.testing.assert_allclose(phase_interpolate(phase, values, 90), 3)
    np.testing.assert_allclose(phase_interpolate(phase, values, 270), -3)
    np.testing.assert_allclose(phase_interpolate(phase, values, 360), 0)


def test_exact_bin_does_not_inherit_nan_from_next_bin():
    phase = np.radians([0, 90, 180, 270])
    values = np.array([0., np.nan, -1., 1.])[:, None, None]
    np.testing.assert_allclose(phase_interpolate(phase, values, 0), 0)
    assert np.isnan(phase_interpolate(phase, values, 45)).all()


def test_temporal_mean_retains_cells_failing_one_phase(tmp_path):
    path = tmp_path / "phase_average.nc"
    with h5py.File(path, "w") as f:
        for coord in "xyz":
            f[coord] = [0., 1.]
        f.attrs["u_inf"] = 4.
        f["phase"] = np.arange(4)*np.pi/2
        f["phase_sample_count"] = [10]*4
        counts = np.full((4, 2, 2, 2), 10)
        counts[0, 0, 0, 0] = 4
        f["u_phase_count"] = counts
        f["u_coherent"] = np.ones(counts.shape)
        f["u_mean"] = np.full((2, 2, 2), 2.)
    with h5py.File(tmp_path / "mean.nc", "w") as f:
        for coord in "xyz":
            f[coord] = [0., 1.]
        f.attrs["input_shape_time_z_y_x"] = [40, 2, 2, 2]
        f["u_mean"] = np.full((2, 2, 2), 2.)
        f["u_count"] = counts.sum(axis=0)
    args = SimpleNamespace(plane_axis="z", plane_value=0, u_inf=None,
                           component="u", mean_component=None, min_valid_fraction=.5,
                           mean_mask="temporal", crop_fraction=0, rotor_diameter=1)
    data = load_plane(path, args)["data"]
    assert data[0, 0, 0] == .5
    assert np.isnan(data[1:, 0, 0]).all()
    args.mean_mask = "shared-phase"
    assert np.isnan(load_plane(path, args)["data"][:, 0, 0]).all()


def test_radial_minimum_counts_spatial_cells_and_preserves_signed_mean():
    values = np.zeros((4, 2, 2, 2))
    values[:, 0, 0, :] = 3
    values[:, 0, 1, :] = -3
    values[:, 1, 0, :] = 6
    values[:, 1, 1, :] = 999
    support = np.ones((2, 2, 2), dtype=bool)
    support[1, 1] = False
    support[1, 0, 1] = False
    radial, counts = radial_reduce(values, support, np.ones((2, 2)), [0, 2], 3)
    np.testing.assert_array_equal(counts, [[3, 2]])
    np.testing.assert_allclose(radial[:, 0, 0], 2)
    assert np.isnan(radial[:, 0, 1]).all()
