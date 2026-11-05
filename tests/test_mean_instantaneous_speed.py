import h5py
import numpy as np

from ptv_flow.postprocess import temporal_average_volume, add_mean_instantaneous_speed
from ptv_flow.reader import FlowDataset
from scripts.plot_radial_wake_deficit import radial_average_wake_deficit


def test_mean_speed_before_averaging_and_backfill(tmp_path):
    raw = tmp_path / "raw.nc"
    with h5py.File(raw, "w") as h5:
        h5["t"] = np.arange(3)
        h5["x"] = [0.]
        h5["y"] = [0., 1.]
        h5["z"] = [0.]
        h5["u"] = np.full((3, 1, 2, 1), 3.)
        h5["v"] = np.broadcast_to(np.array([4., -4., np.nan])[:, None, None, None], (3, 1, 2, 1))
        h5["w"] = np.zeros((3, 1, 2, 1))
    path = tmp_path / "mean.nc"
    with FlowDataset(raw) as flow:
        temporal_average_volume(flow, path, chunk_size=1, zero_mask="vector",
                                invalid_samples="zero-or-nan", u_inf=10)
    with h5py.File(path, "r+") as mean:
        np.testing.assert_allclose(mean["abs_U"][:], 3)
        np.testing.assert_allclose(mean["mean_instantaneous_speed"][:], 5)
        np.testing.assert_array_equal(mean["mean_instantaneous_speed_count"][:], 2)
        del mean["mean_instantaneous_speed"]
        del mean["mean_instantaneous_speed_count"]
    add_mean_instantaneous_speed(path, chunk_size=2)
    add_mean_instantaneous_speed(path, chunk_size=2)
    with h5py.File(path) as mean:
        np.testing.assert_allclose(mean["mean_instantaneous_speed"][:], 5)
        np.testing.assert_allclose(mean["abs_U"][:], 3)
    options = dict(axis_y=0, axis_z=0, radial_bin_width=2,
                   invalid_samples="zero-or-nan", require_all_components=False,
                   u_inf=None, crop_fraction=0, velocity_mode="mean-speed")
    profile = radial_average_wake_deficit(path, min_valid_fraction=0.5, **options)
    np.testing.assert_allclose(profile.wake_deficit, 0.5)
    profile = radial_average_wake_deficit(path, min_valid_fraction=0.9, **options)
    assert np.isnan(profile.wake_deficit).all()
