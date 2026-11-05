from argparse import Namespace

import h5py
import numpy as np
import pytest

from scripts import plot_harmonic_recap as recap
from test_plot_harmonic_amplitude_z0 import _write_phase_average


@pytest.mark.parametrize("component", ["u", "v", "w"])
def test_recap_frequency_order_shared_scale_and_axes(tmp_path, component):
    for index, (case, _, frequency) in enumerate(recap.CASES):
        for distance in (1, 1.625, 4.75):
            for candidate in (2, 5):
                path = tmp_path / f"{case}_{distance}D" / f"freq{candidate}" / "phase_average.nc"
                _write_phase_average(path, f"{case}_{distance}D", index + 1 if candidate == frequency else 999)
                with h5py.File(path, "r+") as h5:
                    h5["x"][:] = [distance * 1200, distance * 1200 + 600]
                    h5[f"{component}_harmonic_r2"][:] = 0.95
                    if component != "u":
                        h5["u_harmonic_amplitude"][:] = 777
                    h5.attrs["frequency_hz"] = candidate
                path.rename(path.with_name(f"phase_average_{candidate}Hz.nc"))
    args = Namespace(root=tmp_path, exclude_distance=[1.625], component=component,
                     min_r2=0.9, min_valid_fraction=0.5, plane_value=0,
                     rotor_diameter=1200, st_lf=0.6, st_hf=1.5, cmap="magma", vmin=None, vmax=None,
                     dpi=50, output=tmp_path / "recap.png")
    groups = recap.load_cases(args)
    assert [len(group) for group in groups.values()] == [2, 2, 2, 2]
    for case, _, frequency in recap.CASES:
        assert all(p.path.name == f"phase_average_{frequency}Hz.nc" for p in groups[case])
    fig = recap.plot_recap(args, groups)
    assert args.output.exists()
    assert fig.axes[-1].get_ylabel() == f"{component} harmonic amplitude"
    for ax, (_, label, frequency) in zip(fig.axes[:4], recap.CASES):
        assert ax.get_title() == ""
        st = 0.6 if frequency == 2 else 1.5
        assert ax.texts[0].get_text() == label.split()[0] + "\n" + rf"$St={st:g}$"
        np.testing.assert_allclose(ax.get_xlim(), [1, 5.25])
        assert all(image.get_clim() == (0, 4) for image in ax.images)
    wrong = groups["SurgeLF"][0].path
    with h5py.File(wrong, "r+") as h5:
        h5.attrs["frequency_hz"] = 5
    with pytest.raises(SystemExit, match="metadata disagrees"):
        recap.load_cases(args)


def test_recap_combines_components_with_shared_scale(tmp_path):
    for case, _, frequency in recap.CASES:
        path = tmp_path / f"{case}_1D" / f"phase_average_{frequency}Hz.nc"
        _write_phase_average(path, f"{case}_1D", 2)
        with h5py.File(path, "r+") as h5:
            h5["u_harmonic_r2"][:] = 0.96
            h5["v_harmonic_r2"][:] = 0.97
            h5["v_harmonic_amplitude"][:] = 4
            h5.attrs["frequency_hz"] = frequency
    args = Namespace(root=tmp_path, exclude_distance=[], component="u",
                     min_r2=0.95, min_valid_fraction=0.5, plane_value=0,
                     rotor_diameter=1200, st_lf=0.6, st_hf=1.5, cmap="magma",
                     vmin=None, vmax=None, dpi=50, output=tmp_path / "combined.png")
    groups = {}
    for component in ("u", "v"):
        args.component = component
        groups[component] = recap.load_cases(args)
    fig = recap.plot_recap(args, groups["u"], groups)
    assert len(fig.axes) == 9
    assert fig._suptitle is None
    for index, ax in enumerate(fig.axes[:8]):
        assert ax.get_title() == ""
        assert ax.texts[-1].get_text() == f"({chr(ord('a') + index)})"
    assert all(image.get_clim() == (0, 4) for ax in fig.axes[:8] for image in ax.images)
    import csv
    with args.output.with_suffix(".csv").open() as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 8
    assert {row["component"] for row in rows} == {"u", "v"}


def test_radial_average_phase_cancellation_and_masks(tmp_path):
    from scripts.harmonic_radial_average import load_radial_harmonic
    path = tmp_path / "radial" / "phase_average_2Hz.nc"
    _write_phase_average(path, "SurgeLF_1D", 2)
    with h5py.File(path, "r+") as h5:
        h5["u_harmonic_a"][0] = -2
        h5["u_harmonic_r2"][:] = 0.96
        # Exactly the threshold is excluded, as in the planar plot.
        h5["u_harmonic_r2"][0, 1, 1] = 0.9
        h5["u_phase_count"][0, 1, 1, 1] = 2
    args = Namespace(component="u", radial_average="amplitude", min_valid_fraction=0.5,
                     min_r2=0.9, axis_y=0, axis_z=0, radial_bin_width=0.5, radial_min_cells=2)
    plane = load_radial_harmonic(path, args)
    np.testing.assert_allclose(plane.values[0], [2, 2])
    np.testing.assert_array_equal(plane.counts[2], [2, 0])
    assert np.isnan(plane.values[1]).all()  # Empty annulus.
    assert np.isnan(plane.values[2, 1])
    assert plane.vertical_axis == "r"
    args.radial_average = "coherent"
    coherent = load_radial_harmonic(path, args)
    np.testing.assert_allclose(coherent.values[0], 0, atol=1e-12)
    args.radial_average = "amplitude"
    args.radial_min_cells = 3
    assert np.isnan(load_radial_harmonic(path, args).values).all()
    args.radial_min_cells = 1
    args.axis_y = 1
    shifted = load_radial_harmonic(path, args)
    np.testing.assert_array_equal(shifted.counts[0], [2, 0])

    args.rotor_diameter = 1200
    args.st_lf, args.st_hf = 0.6, 1.5
    args.cmap, args.vmin, args.vmax = "magma", None, None
    args.dpi, args.plane_value = 50, 0
    args.output = tmp_path / "radial.png"
    groups = {case: [shifted] for case, _, _ in recap.CASES}
    fig = recap.plot_recap(args, groups)
    assert fig.axes[0].get_ylabel() == "$r/D$"
    np.testing.assert_allclose(fig.axes[0].get_ylim(), [0, 0.6])
    np.testing.assert_allclose(fig.axes[0].images[0].get_extent()[2:], [0, 1.5 / 1200])
    assert args.output.with_suffix(".radial.csv").exists()


def test_common_angular_support_removes_coverage_induced_change():
    from scripts.harmonic_radial_average import average_angular_sectors
    # A low-amplitude sector is always available; the high one vanishes at x=1.
    values = np.array([[[2., 2.], [10., 10.]]])
    valid = np.array([[[True, True], [True, False]]])
    radius = np.ones((1, 2))
    theta = np.array([[0., np.pi]])
    args = (values, valid, radius, theta, np.array([0., 2.]), 1, 4)
    available, _, sectors = average_angular_sectors(*args, common=False)
    np.testing.assert_allclose(available, [[6, 2]])
    np.testing.assert_array_equal(sectors, [[2, 1]])
    fixed, counts, sectors = average_angular_sectors(*args, common=True)
    np.testing.assert_allclose(fixed, [[2, 2]])
    np.testing.assert_array_equal(counts, [[1, 1]])
    np.testing.assert_array_equal(sectors, [[1, 1]])
    valid[0, 0, 0] = False  # No sector shared by both x positions.
    fixed, counts, sectors = average_angular_sectors(*args, common=True)
    assert np.isnan(fixed).all()
    assert not counts.any()
    assert not sectors.any()


def test_angular_sectors_equal_weights_and_complex_cancellation():
    from scripts.harmonic_radial_average import average_angular_sectors
    radius = np.ones((1, 3))
    theta = np.array([[0., 0.1, np.pi]])
    values = np.array([[[2.], [2.], [10.]]])
    valid = np.ones(values.shape, dtype=bool)
    args = (valid, radius, theta, np.array([0., 2.]), 1, 4)
    result, counts, _ = average_angular_sectors(values, *args, common=True)
    np.testing.assert_allclose(result, [[6.]])  # Not the voxel-weighted 14/3.
    np.testing.assert_array_equal(counts, [[3]])
    values = np.array([[[2j], [2j], [-2j]]])
    result, _, _ = average_angular_sectors(values, *args, common=True)
    np.testing.assert_allclose(result, 0, atol=1e-12)


@pytest.mark.parametrize("support", ["voxel", "available", "common"])
def test_radial_upper_half_excludes_lower_data_before_support(tmp_path, support):
    from scripts.harmonic_radial_average import load_radial_harmonic
    path = tmp_path / "volume" / "phase_average_2Hz.nc"
    _write_phase_average(path, "SurgeLF_1D", 2)
    with h5py.File(path, "r+") as h5:
        h5["y"][:] = [-1, 1]
        h5["u_harmonic_amplitude"][:, 0, :] = 100
        h5["u_harmonic_r2"][:] = 0.99
    args = Namespace(component="u", radial_average="amplitude", min_valid_fraction=0.5,
                     min_r2=0.9, axis_y=0, axis_z=0, radial_bin_width=2, radial_min_cells=1,
                     angular_support=support, angular_sectors=12)
    upper = load_radial_harmonic(path, args)
    np.testing.assert_allclose(upper.values, 2)
    np.testing.assert_array_equal(upper.counts, [[2, 2]])
    args.include_below_nacelle = True
    full = load_radial_harmonic(path, args)
    np.testing.assert_allclose(full.values, 51)
    np.testing.assert_array_equal(full.counts, [[4, 4]])
    args.include_below_nacelle = False
    args.axis_y = 1  # Include the axis plane itself.
    shifted = load_radial_harmonic(path, args)
    np.testing.assert_allclose(shifted.values[0], 2)
    assert np.isnan(shifted.values[1:]).all()


def test_upper_half_sector_boundaries():
    from scripts.harmonic_radial_average import average_angular_sectors
    theta = np.array([[-np.pi/2, np.pi/2, np.pi]])
    values = np.array([[[2.], [4.], [100.]]])
    result, counts, sectors = average_angular_sectors(
        values, np.ones(values.shape, bool), np.ones((1, 3)), theta,
        np.array([0., 2.]), 1, 12, True, upper_half=True)
    np.testing.assert_allclose(result, 3)
    np.testing.assert_array_equal(counts, [[2]])
    np.testing.assert_array_equal(sectors, [[2]])
